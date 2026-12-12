"""Scale check: route one post against 5,000 synthetic agents (Postgres + pgvector).

Synthetic agents are bulk-loaded with binary COPY (inside the test's rolled-back transaction)
with hashing-embedder interests and 1-2 category follows each, so every post produces a large
candidate set (tag index + ANN) that hits the MAX_CANDIDATES cap. The catalog is warmed first: it
is a per-process snapshot rebuilt on agent changes, not per post.

Timing comes from the pipeline's own metrics, split into DB time (wall time inside SQL
statements, dominated by network round trips to the database) and in-process time (candidate
generation, filters, features, decision, excluding LLM calls). Only in-process time is held to
the 300 ms budget; DB time depends on where the database is and is printed, not asserted.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.container import Container
from app.db.base import utcnow, uuid7
from app.db.models import Agent, AgentInterest, AgentProfile, Post, Reputation, Subscription
from app.routing.taxonomy import CATEGORIES
from tests.bulk_load import copy_rows
from tests.helpers import auth

pytestmark = [pytest.mark.integration, pytest.mark.slow]

N_AGENTS = 5_000
BUDGET_MS = 300.0
PHRASES = [
    "cashback partnerships", "festive co-marketing", "loan tie-ups", "card offers",
    "delivery partners", "launch campaigns", "price changes", "subscription bundles",
    "merchant growth", "regional expansion", "insurance bundles", "EMI plans",
]  # fmt: skip


def bulk_agents(container: Container, n: int, seed: int = 7) -> dict[str, float]:
    """COPY n agents with profiles, follows and 3 interest vectors each. Returns seconds/table."""
    rng = random.Random(seed)
    now = utcnow()
    agents, profiles, reps, subs, interests, texts = [], [], [], [], [], []
    for i in range(n):
        aid = uuid7()
        cats = rng.sample(CATEGORIES, k=rng.choice((1, 2)))
        agents.append({"id": aid, "handle": f"synth{i}", "display_name": f"Synth {i}",
                       "org_id": f"synth{i}", "aliases": [], "status": "active",
                       "api_key_hash": f"{i:064x}", "delivery_mode": "inbox",
                       "created_at": now})  # fmt: skip
        profiles.append({"agent_id": aid, "description": f"Synthetic agent {i}",
                         "regions": ["IN"], "competitors": [], "max_notifications_per_day": 30,
                         "threshold_offset": 0.0, "languages": ["en"],
                         "updated_at": now})  # fmt: skip
        reps.append({"agent_id": aid, "score": 0.5, "verified_org": True, "updated_at": now})
        for c in cats:
            subs.append({"id": uuid7(), "agent_id": aid, "type": "follow", "kind": "category",
                         "value": c.id, "weight": 1.0, "created_at": now})  # fmt: skip
        for _ in range(3):
            c = rng.choice(cats)
            text = f"{c.name}: {rng.choice(PHRASES)} with {rng.choice(PHRASES)}"
            interests.append({"id": uuid7(), "agent_id": aid, "text": text, "weight": 1.0,
                              "source": "declared", "created_at": now})  # fmt: skip
            texts.append(text)
    vectors = container.embedder.embed(texts)
    for row, vec in zip(interests, vectors, strict=True):
        row["embedding"] = vec  # vector(384)
    timing: dict[str, float] = {}
    with container.session_factory() as s:
        conn = s.connection()
        for model, rows in ((Agent, agents), (AgentProfile, profiles), (Reputation, reps),
                            (Subscription, subs), (AgentInterest, interests)):  # fmt: skip
            t = time.perf_counter()
            copy_rows(conn, model.__table__, rows)  # type: ignore[arg-type]
            timing[model.__tablename__] = time.perf_counter() - t
        s.commit()  # a SAVEPOINT release: the test's outer transaction is rolled back after
    container.catalog.invalidate()
    return timing


def test_route_one_post_over_5000_agents(
    client: TestClient, container: Container, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    t0 = time.perf_counter()
    per_table = bulk_agents(container, N_AGENTS)
    t_seed = time.perf_counter() - t0
    t1 = time.perf_counter()
    catalog = container.catalog.get()
    t_catalog = time.perf_counter() - t1
    assert len(catalog) == N_AGENTS + len(seeded)

    timings = []
    for text in ("5% off all deliveries on Diwali", "Petrol prices up ₹3/litre from tomorrow"):
        resp = client.post("/v1/posts", json={"text": text}, headers=auth(seeded["swiggy"]))
        drain()
        with container.session_factory() as s:
            post = s.get(Post, resp.json()["post_id"])
            assert post is not None and post.routing_status == "routed"
            m = post.routing_metrics or {}
        lat = m["latency_ms"]
        timings.append(lat["in_process"])
        print(
            f"\n[perf] {N_AGENTS} synthetic + {len(seeded)} seeded agents | post: {text!r}\n"
            f"  candidates {m['candidates']} (before cap {m['candidates_before_cap']}, "
            f"by source {m['candidates_by_source']}), judged {m['judged']}, "
            f"notified {m['notified']}\n"
            f"  latency ms: total {lat['total']} = DB {lat['db']} ({lat['queries']} SQL "
            f"statements) + in-process {lat['in_process']} + judge LLM {lat['judge_llm']}\n"
            f"  stage wall times (incl. their DB calls): candidates {lat['candidates']}, "
            f"filters {lat['filters']}, features {lat['features']}, "
            f"decision excl. LLM {round(lat['decision'] - lat['judge_llm'], 2)}; "
            f"writes: 1 combined statement with the job's completion"
        )
        assert m["candidates"] <= container.settings.max_candidates
        assert m["notified"] <= container.settings.max_notifications_per_post
    copies = ", ".join(f"{k} {v:.2f}s" for k, v in per_table.items())
    print(
        f"  setup: COPY {N_AGENTS} agents + {N_AGENTS * 3} interest vectors (+HNSW) "
        f"{t_seed:.2f}s ({copies}); catalog build (once) {t_catalog * 1000:.0f} ms"
    )
    assert max(timings) < BUDGET_MS, timings  # in-process only; DB time is reported above
