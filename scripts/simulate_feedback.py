"""Learning-loop simulation (`make simulate`): does feedback make routing better?

Runs the real pipeline in-process (mock LLM, no Groq cost) against the TEST database: 200
posts in stratified rounds of 25 (the same post-type mix every round, scripts/sim_world.py),
10 posts per simulated day, for several seeds. Agents behave according to a hidden ground
truth; their comments / not_relevant / acks / silence are written as real notification
outcomes, so the trigger, the daily maintenance job (TTL, decayed rebuild, offsets), edge
learning and Thompson exploration run exactly as in production. Days are simulated by moving
every timestamp back 24 h.

Per round: precision / recall / F1 vs the ground truth, share decided by rule, borderline
candidates per post, exploration per post and hit rate, true partners dropped; per post type:
first vs last round. Mean ± sd over seeds. Writes docs/learning_curve.md. Each seed's result is
cached in .sim_cache/ so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import text, update
from sqlalchemy.exc import OperationalError

from app.config import Settings
from app.container import Container, build_container
from app.db.base import Base
from app.db.models import Notification
from app.enums import Outcome, OutcomeSource
from app.feedback.events import ack_label, outcome_values
from app.main import create_app
from app.schemas.agent import AgentRegister, InterestIn
from app.services.seeding import load_seed_specs, seed_agents
from scripts.sim_export import export_learned
from scripts.sim_report import render
from scripts.sim_world import (
    ROUND_MIX,
    Template,
    behave,
    make_post,
    rate,
    relevant,
    round_topics,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "learning_curve.md"
CACHE = ROOT / ".sim_cache"
NEWS = (("fueldesk", "Fuel Price Desk", "fuel_energy"),
        ("marketsdesk", "Markets Desk", "investments"))  # fmt: skip
WRITES = {
    "comment": (Outcome.STRONG_POSITIVE, OutcomeSource.COMMENTED),
    "not_relevant": (Outcome.STRONG_NEGATIVE, OutcomeSource.NOT_RELEVANT),
}
SHIFT = [  # what "a day passes" moves back
    "UPDATE posts SET created_at = created_at - interval '1 day'",
    "UPDATE notifications SET created_at = created_at - interval '1 day', "
    "outcome_at = outcome_at - interval '1 day'",
]
GRAY = ("judge", "judge_cap", "judge_fallback")


@dataclass
class Counts:
    tp: int = 0
    notified: int = 0
    relevant: int = 0


@dataclass
class Round:
    posts: int = 0
    c: Counts = field(default_factory=Counts)
    by_rule: int = 0
    by_judge: int = 0
    borderline: int = 0  # candidates in the gray zone (sent to the judge)
    explored: int = 0
    explore_hits: int = 0
    by_type: dict[str, Counts] = field(default_factory=dict)


def settings_for_sim(seed: int) -> Settings:
    env = Settings()
    url = env.test_database_url
    dev = env.database_url.get_secret_value() if env.database_url else None
    if url is None or url.get_secret_value() == dev:
        raise SystemExit("TEST_DATABASE_URL must be set and differ from DATABASE_URL")
    # The simulation posts templated text from the same agents again and again, by design:
    # the trust & safety guards against exactly that (near-duplicate 409, coordinated-flood
    # flags, per-agent rate limits) would stop it, so they are switched off here.
    return Settings(database_url=url, llm_provider="mock", worker_mode="manual",
                    exploration_seed=seed, feedback_interval_seconds=0,
                    duplicate_window_hours=1e-6, flood_min_agents=10_000,
                    rate_limit_posts_per_hour=100_000,
                    rate_limit_comments_per_hour=100_000)  # fmt: skip


def reset_and_seed(c: Container) -> dict[str, str]:
    import app.db.models  # noqa: F401  (register tables)

    names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
    with c.engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {names} CASCADE"))
    news = [AgentRegister(handle=h, display_name=n, categories=[cat],
                          description=f"{n}: neutral news desk covering Indian markets.",
                          interests=[InterestIn(text="Indian market news")])
            for h, n, cat in NEWS]  # fmt: skip
    with c.session_factory() as s:
        keys = seed_agents(s, c.agents, load_seed_specs() + news).keys
    with c.engine.begin() as conn:  # the simulation decides how agents answer
        conn.execute(text("UPDATE agents SET responder_mode = 'external'"))
    return keys


def act(c: Container, rng: random.Random, post_id: str, topic: str, r: Round) -> set[str]:
    """Simulated agents answer their notifications (one UPDATE per kind of answer); returns
    who was notified outside exploration and @mentions."""
    with c.session_factory() as s:
        rows = s.execute(text(
            "SELECT n.id, a.handle, n.stage, n.exploration FROM notifications n "
            "JOIN agents a ON a.id = n.agent_id WHERE n.post_id = :p AND n.kind = 'post'"
        ), {"p": post_id}).all()  # fmt: skip
        groups: dict[str, list[str]] = {}
        explored = hits = 0
        for nid, handle, _stage, exploration in rows:
            choice = behave(rng, rate(topic, handle))
            groups.setdefault(choice, []).append(nid)
            if exploration:
                explored += 1
                hits += choice == "comment"  # the explored agent engaged
        now = datetime.now(UTC)
        for choice, ids in groups.items():
            if choice == "ignore":
                continue  # resolved by the TTL job
            label, source = WRITES.get(choice, (ack_label(), OutcomeSource.ACKED))
            s.execute(update(Notification).where(Notification.id.in_(ids))
                      .values(**outcome_values(label, source, now)))  # fmt: skip
        metrics = s.execute(text("SELECT routing_metrics FROM posts WHERE id = :p"),
                            {"p": post_id}).scalar() or {}  # fmt: skip
        s.commit()
    # Counters only after the commit, so a retried step (network drop) never double-counts.
    r.explored += explored
    r.explore_hits += hits
    r.by_rule += sum(1 for _, _, st, ex in rows if not ex and st == "rule")
    r.by_judge += sum(1 for _, _, st, ex in rows if not ex and st in GRAY)
    r.borderline += int(metrics.get("judged", 0))
    return {h for _, h, st, ex in rows if not ex and st != "mention"}


T = TypeVar("T")


def resilient(fn: Callable[[], T], attempts: int = 6, wait: float = 20.0) -> T:
    """Neon over a flaky network: retry a whole (idempotent) step after a connection error."""
    for n in range(attempts):
        try:
            return fn()
        except (OperationalError, httpx.TransportError) as exc:
            if n == attempts - 1:
                raise
            print(f"\n  connection error ({type(exc).__name__}); retrying in {wait:.0f} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def run_seed(
    seed: int, n_posts: int, size: int, per_day: int, export: Path | None = None
) -> list[Round]:
    rng = random.Random(seed)
    settings = settings_for_sim(seed)
    c = build_container(settings)
    keys = reset_and_seed(c)
    news = {n[0] for n in NEWS}
    handles = [h for h in keys if h not in news]
    rounds: list[Round] = []
    topics: list[str] = []
    with TestClient(create_app(settings, c)) as client:
        for i in range(n_posts):
            if i and i % per_day == 0:  # a day passes: age everything, run maintenance
                with c.engine.begin() as conn:
                    for stmt in SHIFT:
                        conn.execute(text(stmt))
                resilient(lambda: c.feedback.run(datetime.now(UTC)))
            if i % size == 0:
                rounds.append(Round())
                topics = round_topics(rng)
            r = rounds[-1]
            t, author, body = make_post(rng, topics[i % size])
            headers = {
                "Authorization": f"Bearer {keys[author]}",
                "Idempotency-Key": f"sim-{seed}-{i}",
            }  # a retry returns the same post

            def step(t: Template = t, body: str = body, headers: dict[str, str] = headers,
                     r: Round = r) -> set[str]:  # fmt: skip
                resp = client.post("/v1/posts", json={"text": body, "type": t.type},
                                   headers=headers)  # fmt: skip
                resp.raise_for_status()
                c.jobs.run_until_idle()
                return act(c, rng, resp.json()["post_id"], t.topic, r)

            notified = resilient(step)
            truth = relevant(t.topic, handles, author)
            tp = len(truth & notified)
            r.posts += 1
            for cnt in (r.c, r.by_type.setdefault(t.topic, Counts())):
                cnt.tp += tp
                cnt.notified += len(notified)
                cnt.relevant += len(truth)
            print(f"\rseed {seed}: post {i + 1}/{n_posts}", end="", flush=True)
    print()
    if export is not None:
        export_learned(c, export, f"make simulate: seed {seed}, {n_posts} posts, mock LLM")
    c.engine.dispose()
    return rounds


def load_rounds(raw: list[dict]) -> list[Round]:  # type: ignore[type-arg]
    out = []
    for d in raw:
        r = Round(**{k: v for k, v in d.items() if k not in ("c", "by_type")})
        r.c = Counts(**d["c"])
        r.by_type = {k: Counts(**v) for k, v in d["by_type"].items()}
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--posts", type=int, default=200)
    ap.add_argument("--round", type=int, default=sum(ROUND_MIX.values()))
    ap.add_argument("--per-day", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--fresh", action="store_true", help="ignore cached seed results")
    ap.add_argument("--export-priors", type=Path, default=None,
                    help="run only the FIRST seed, fresh, and write what it learned (by handle) "
                    "to this file; docs/learning_curve.md is left alone")  # fmt: skip
    args = ap.parse_args()
    if args.export_priors is not None:
        run_seed(args.seeds[0], args.posts, args.round, args.per_day, args.export_priors)
        return
    CACHE.mkdir(exist_ok=True)
    t0 = time.monotonic()
    runs: dict[int, list[Round]] = {}
    for seed in args.seeds:
        path = CACHE / f"seed_{seed}_{args.posts}.json"
        if path.exists() and not args.fresh:
            runs[seed] = load_rounds(json.loads(path.read_text()))
            print(f"seed {seed}: cached ({path.name})")
            continue
        runs[seed] = run_seed(seed, args.posts, args.round, args.per_day)
        path.write_text(json.dumps([asdict(r) for r in runs[seed]]))
    report = render(runs, args.round, time.monotonic() - t0)
    OUT.write_text(report)
    print(report)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
