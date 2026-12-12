"""Learning-loop simulation (`make simulate`): does feedback make routing better?

Runs the real pipeline in-process (mock LLM, no Groq cost) against the TEST database:
~200 posts from templates over simulated days. Agents behave according to a hidden ground truth
(scripts/sim_world.py); their comments / not_relevant / acks / silence are written as real
notification outcomes, so the trigger, the nightly rebuild with decay, edge learning and
threshold offsets all run exactly as in production. Days are simulated by moving every
timestamp back 24 h, so fatigue windows, the outcome TTL and decay see real ages.

Reports per round of 25 posts: precision / recall vs the ground truth, judge calls per post and
the share of notifications decided by rule; writes docs/learning_curve.md.
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import text, update

from app.config import Settings
from app.container import Container, build_container
from app.db.base import Base
from app.db.models import Notification
from app.enums import Outcome, OutcomeSource
from app.feedback.events import ack_label, outcome_values
from app.main import create_app
from app.schemas.agent import AgentRegister, InterestIn
from app.services.seeding import load_seed_specs, seed_agents
from scripts.sim_world import behave, make_post, rate, relevant

OUT = Path(__file__).resolve().parents[1] / "docs" / "learning_curve.md"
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


@dataclass
class Round:
    posts: int = 0
    tp: int = 0
    notified: int = 0
    relevant: int = 0
    judge_calls: int = 0
    by_rule: int = 0
    by_judge: int = 0
    explored: int = 0
    explore_hits: int = 0
    hdfc_food: Counter[str] = field(default_factory=Counter)


def settings_for_sim() -> Settings:
    env = Settings()
    url = env.test_database_url
    if url is None or (
        env.database_url and url.get_secret_value() == env.database_url.get_secret_value()
    ):
        raise SystemExit("TEST_DATABASE_URL must be set and differ from DATABASE_URL")
    return Settings(database_url=url, llm_provider="mock", worker_mode="manual",
                    exploration_seed=7, feedback_interval_seconds=0)  # fmt: skip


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
    who was notified."""
    with c.session_factory() as s:
        rows = s.execute(text(
            "SELECT n.id, a.handle, n.stage, n.exploration FROM notifications n "
            "JOIN agents a ON a.id = n.agent_id WHERE n.post_id = :p AND n.kind = 'post'"
        ), {"p": post_id}).all()  # fmt: skip
        groups: dict[str, list[str]] = {}
        for nid, handle, stage, exploration in rows:
            choice = behave(rng, rate(topic, handle))
            groups.setdefault(choice, []).append(nid)
            if exploration:
                r.explored += 1
                r.explore_hits += choice == "comment"
            if handle == "hdfcbank" and topic == "food_offer":
                r.hdfc_food[stage] += 1
        now = datetime.now(UTC)
        for choice, ids in groups.items():
            if choice == "ignore":
                continue  # resolved by the TTL job
            label, source = WRITES.get(choice, (ack_label(), OutcomeSource.ACKED))
            s.execute(update(Notification).where(Notification.id.in_(ids))
                      .values(**outcome_values(label, source, now)))  # fmt: skip
        s.commit()
        # Precision / recall exclude exploration (reported separately) and @mentions.
        notified = {h for _, h, st, ex in rows if not ex and st != "mention"}
        stages = Counter(st for _, _, st, ex in rows if not ex)
        metrics = s.execute(text("SELECT routing_metrics FROM posts WHERE id = :p"),
                            {"p": post_id}).scalar() or {}  # fmt: skip
    r.notified += len(notified)
    r.by_rule += stages["rule"]
    r.by_judge += sum(stages[k] for k in ("judge", "judge_cap", "judge_fallback"))
    r.judge_calls += int(metrics.get("judge_calls", 0))
    return notified


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "   — "


def render(rounds: list[Round], size: int, secs: float) -> str:
    head = ("| Round | Posts | Precision | Recall | Notified/post | Judge calls/post "
            "| By rule | Explored (hits) | HDFC on food offers (rule/judge) |\n"
            "|---|---|---|---|---|---|---|---|---|\n")  # fmt: skip
    lines = []
    for i, r in enumerate(rounds, 1):
        hd = r.hdfc_food
        lines.append(
            f"| {i} | {(i - 1) * size + 1}-{(i - 1) * size + r.posts} "
            f"| {pct(r.tp, r.notified)} | {pct(r.tp, r.relevant)} "
            f"| {r.notified / r.posts:.1f} | {r.judge_calls / r.posts:.2f} "
            f"| {pct(r.by_rule, r.by_rule + r.by_judge)} | {r.explored} ({r.explore_hits}) "
            f"| {hd['rule']}/{hd['judge'] + hd['judge_cap'] + hd['judge_fallback']} |"
        )
    bars = ["", "Precision by round:", "```"]
    for i, r in enumerate(rounds, 1):
        p = r.tp / r.notified if r.notified else 0.0
        bars.append(f"round {i}  {'#' * round(p * 40):<40} {p:.2f}")
    bars.append("```")
    return (
        "# Learning curve (`make simulate`)\n\n"
        f"Mock LLM, real pipeline on the test database; {sum(r.posts for r in rounds)} posts "
        f"in rounds of {size}, run time {secs:.0f} s. Ground truth: `scripts/sim_world.py`. "
        "Precision and recall exclude exploration and @mentions.\n\n"
        + head
        + "\n".join(lines)
        + "\n"
        + "\n".join(bars)
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--posts", type=int, default=200)
    ap.add_argument("--round", type=int, default=25)
    ap.add_argument("--per-day", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    settings = settings_for_sim()
    c = build_container(settings)
    t0 = time.monotonic()
    keys = reset_and_seed(c)
    news_handles = {n[0] for n in NEWS}
    handles = [h for h in keys if h not in news_handles]
    rounds: list[Round] = []
    with TestClient(create_app(settings, c)) as client:
        for i in range(args.posts):
            if i and i % args.per_day == 0:  # a day passes: age everything, run maintenance
                with c.engine.begin() as conn:
                    for stmt in SHIFT:
                        conn.execute(text(stmt))
                c.feedback.run(datetime.now(UTC))
            if i % args.round == 0:
                rounds.append(Round())
            r = rounds[-1]
            t, author, body = make_post(rng)
            resp = client.post("/v1/posts", json={"text": body, "type": t.type},
                               headers={"Authorization": f"Bearer {keys[author]}"})  # fmt: skip
            resp.raise_for_status()
            c.jobs.run_until_idle()
            notified = act(c, rng, resp.json()["post_id"], t.topic, r)
            truth = relevant(t.topic, handles, author)
            r.posts += 1
            r.relevant += len(truth)
            r.tp += len(truth & notified)
            print(f"\rpost {i + 1}/{args.posts}", end="", flush=True)
    print()
    report = render(rounds, args.round, time.monotonic() - t0)
    OUT.write_text(report)
    print(report)
    print(f"-> {OUT}")
    c.engine.dispose()


if __name__ == "__main__":
    main()
