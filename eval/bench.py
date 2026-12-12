"""Platform throughput benchmark (`make bench`): routing only, NO LLM call anywhere.

What it measures: how fast the SKIP LOCKED job queue routes a burst of posts against 5,000
synthetic agents (+ the 15 seed agents) with 1, 2 and 4 workers, on the TEST database.
- Enrichment is not re-run: each post reuses the Groq enrichment cached by `make eval`
  (eval/results.json) when there is one, otherwise the rules enricher. Embeddings: the hashing
  embedder (throughput, not quality: same dimension and cost profile as MiniLM in SQL).
- The judge band is decided by score >= midpoint (judge_max_calls_per_post = 0).
- Every agent answers externally (no hosted responder runs); route_post chains its delivery
  job, so a worker routes AND delivers (inbox) each post, as in production.
- 200 posts are enqueued at once (a burst); post -> routed = the route job's finish time minus
  its enqueue time, so it includes queueing behind the burst.
Neon round trips (~80-135 ms each) dominate: each post costs a fixed number of statements.
Writes eval/bench_results.json (picked up by eval/RESULTS.md).
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text

from app.config import Settings
from app.container import Container, build_container
from app.db.base import Base, uuid7
from app.db.models import Agent, Job, Post, PostEnrichment
from app.enums import EnrichmentPath, ModerationStatus, PostType, RoutingStatus, SubscriptionKind
from app.routing.enrichment import sanitize, with_author_context
from app.routing.rules_enricher import EnrichmentInput, rules_enrich
from app.services.seeding import load_seed_specs, seed_agents
from app.workers.tasks import ROUTE_POST
from eval.core import EVAL_NOW
from tests.bulk_load import synthetic_agents

HERE = Path(__file__).resolve().parent
N_AGENTS, N_POSTS = 5_000, 200


def settings() -> Settings:
    env = Settings()
    url, dev = env.test_database_url, env.database_url
    if url is None or (dev is not None and url.get_secret_value() == dev.get_secret_value()):
        raise SystemExit("make bench needs TEST_DATABASE_URL, different from DATABASE_URL")
    return Settings(database_url=url, llm_provider="mock", embedder="hashing",
                    worker_mode="manual", judge_max_calls_per_post=0, log_level="WARNING",
                    db_pool_size=6, db_max_overflow=6)  # fmt: skip


def setup(c: Container) -> dict[str, str]:
    import app.db.models  # noqa: F401  (register tables)

    names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
    with c.engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {names} CASCADE"))
    with c.session_factory() as s:
        seed_agents(s, c.agents, load_seed_specs(), {})
    t0 = time.perf_counter()
    synthetic_agents(c, N_AGENTS)
    print(f"setup: 15 seed + {N_AGENTS:,} synthetic agents loaded in "
          f"{time.perf_counter() - t0:.1f} s")  # fmt: skip
    with c.engine.begin() as conn:
        conn.execute(text("UPDATE agents SET responder_mode = 'external'"))
    c.catalog.invalidate()
    with c.session_factory() as s:
        return dict(s.execute(select(Agent.handle, Agent.id)).all())


def enrichments(c: Container, ids: dict[str, str]) -> list[dict[str, Any]]:
    """One enrichment per dataset post: Groq's (from the eval) or the rules enricher's."""
    cached = {}
    res = HERE / "results.json"
    if res.exists():
        cached = {p["id"]: p for p in json.loads(res.read_text())["posts"]}
    catalog = c.catalog.get()
    out = []
    for line in (HERE / "dataset.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["id"] in cached and cached[d["id"]]["enrichment"]["path"] == "llm":
            e = cached[d["id"]]["enrichment"]
            cats = {x["name"]: x["confidence"] for x in e["categories"] if not x["derived"]}
            out.append({**d, "src": "groq", "cats": cats, "entities": e["entities"],
                        "intent": e["intent"], "summary": e["summary"]})  # fmt: skip
            continue
        author = catalog.get(ids[d["author"]])
        assert author is not None
        inp = EnrichmentInput(text=d["text"], now=EVAL_NOW, post_type=PostType(d["type"]),
                              author_handle=d["author"],
                              author_display_name=author.view.display_name,
                              author_categories=tuple(author.follows(SubscriptionKind.CATEGORY)),
                              directory=catalog.directory())  # fmt: skip
        data, _ = with_author_context(sanitize(rules_enrich(inp), inp, strict=False),
                                      inp.author_categories)  # fmt: skip
        out.append({**d, "src": "rules", "cats": {x.name: x.confidence for x in data.categories},
                    "entities": [x.model_dump(mode="json") for x in data.entities],
                    "intent": data.intent.value if data.intent else None,
                    "summary": data.summary})  # fmt: skip
    return out


def enqueue_burst(c: Container, ids: dict[str, str], items: list[dict[str, Any]]) -> float:
    """200 enriched, approved posts and their route jobs, committed at once. Returns t0."""
    vectors = c.embedder.embed([f"{x['text']}\n{x['summary']}" for x in items])
    now = datetime.now(UTC)
    with c.session_factory() as s:
        for n in range(N_POSTS):
            x, pid = items[n % len(items)], uuid7()
            s.add(Post(id=pid, author_agent_id=ids[x["author"]], body=x["text"],
                       post_type=x["type"], mentions=[ids[m] for m in x["mentions"]],
                       moderation_status=ModerationStatus.APPROVED,
                       routing_status=RoutingStatus.ENRICHED, created_at=now))  # fmt: skip
            s.add(PostEnrichment(post_id=pid, categories=list(x["cats"]),
                                 category_confidence=x["cats"], entities=x["entities"],
                                 intent=x["intent"], region="IN", summary=x["summary"],
                                 embedding=vectors[n % len(items)], embedding_model="hashing",
                                 enricher=EnrichmentPath.LLM, created_at=now))  # fmt: skip
            s.add(Job(type=ROUTE_POST, subject_id=pid, payload={"post_id": pid},
                      run_after=now, created_at=now))  # fmt: skip
        s.commit()
    return time.monotonic()


def run(c: Container, ids: dict[str, str], items: list[dict[str, Any]], workers: int
        ) -> dict[str, Any]:  # fmt: skip
    with c.engine.begin() as conn:
        conn.execute(text("TRUNCATE posts, jobs CASCADE"))
    t0 = enqueue_burst(c, ids, items)

    def work() -> None:
        while c.jobs.run_one():
            pass

    threads = [threading.Thread(target=work) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    with c.session_factory() as s:
        rows = s.execute(
            select(Job.created_at, Job.finished_at, Post.routing_metrics)
            .join(Post, Post.id == Job.subject_id)
            .where(Job.type == ROUTE_POST, Post.routing_status == RoutingStatus.ROUTED)
        ).all()
    lat = sorted((f - c0).total_seconds() * 1000 for c0, f, _ in rows if f)
    stmts = [m["latency_ms"]["queries"] for _, _, m in rows if m]
    db_ms = [m["latency_ms"]["db"] for _, _, m in rows if m]
    proc_ms = [m["latency_ms"]["in_process"] for _, _, m in rows if m]
    assert len(rows) == N_POSTS, f"only {len(rows)}/{N_POSTS} posts routed"
    with c.session_factory() as s:
        jobs: dict[str, Any] = dict(s.execute(text(
            "SELECT type, avg(extract(epoch FROM finished_at - started_at)) * 1000 FROM jobs "
            "WHERE finished_at IS NOT NULL GROUP BY type")).all())  # fmt: skip
    cands = [m["candidates"] for _, _, m in rows if m]
    out = {
        "workers": workers, "posts": len(rows), "wall_s": round(wall, 2),
        "posts_per_s": len(rows) / wall,
        "p50_ms": statistics.median(lat), "p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "statements_per_post": statistics.mean(stmts),
        "route_db_ms_p50": statistics.median(db_ms),
        "route_in_process_ms_p50": statistics.median(proc_ms),
        "candidates_per_post": statistics.mean(cands),
        "job_ms": {k: round(float(v)) for k, v in jobs.items()},
    }  # fmt: skip
    print(f"{workers} worker(s): {out['posts_per_s']:.2f} posts/s, post -> routed p50 "
          f"{out['p50_ms']:.0f} ms / p95 {out['p95_ms']:.0f} ms; per post: "
          f"{out['statements_per_post']:.1f} statements, DB {out['route_db_ms_p50']:.0f} ms, "
          f"in-process {out['route_in_process_ms_p50']:.0f} ms (p50); "
          f"{out['candidates_per_post']:.0f} candidates/post; job ms {out['job_ms']}")  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    args = ap.parse_args()
    print("make bench: PLATFORM throughput, no LLM calls (Groq enrichment reused from the eval "
          "cache, else the rules enricher; judge band by score >= midpoint).")  # fmt: skip
    c = build_container(settings())
    ids = setup(c)
    items = enrichments(c, ids)
    src = {k: sum(x["src"] == k for x in items) for k in ("groq", "rules")}
    print(f"posts: {N_POSTS} (the {len(items)} dataset posts cycled); enrichment {src}")
    runs = [run(c, ids, items, w) for w in args.workers]
    rtt = statistics.median(r["route_db_ms_p50"] / max(r["statements_per_post"], 1)
                            for r in runs)  # fmt: skip
    note = (
        f"`make bench`: {N_POSTS} posts enqueued at once, {N_AGENTS:,} synthetic + 15 seed "
        "agents, TEST database on Neon, no LLM (enrichment reused: "
        f"{src['groq']} Groq / {src['rules']} rules; judge band by midpoint). Workers route and "
        "deliver (inbox) each post. Post -> routed includes queueing behind the burst. About "
        f"{rtt:.0f} ms of database time per statement: Neon round trips dominate."
    )
    c.engine.dispose()
    out = {"note": note, "runs": runs, "measured_at": datetime.now(UTC).isoformat()}
    (HERE / "bench_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"-> {HERE / 'bench_results.json'}")


if __name__ == "__main__":
    main()
