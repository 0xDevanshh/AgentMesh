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

import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.container import Container
from app.db.models import Post
from tests.bulk_load import synthetic_agents
from tests.helpers import auth

pytestmark = [pytest.mark.integration, pytest.mark.slow]

N_AGENTS = 5_000
BUDGET_MS = 300.0


def test_route_one_post_over_5000_agents(
    client: TestClient, container: Container, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    t0 = time.perf_counter()
    per_table = synthetic_agents(container, N_AGENTS)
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
