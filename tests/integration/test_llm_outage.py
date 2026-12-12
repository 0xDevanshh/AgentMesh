"""Routing never fails because of the LLM: with every LLM call failing, a post is still enriched
(rules fallback), routed (judge band decided by score vs midpoint), delivered, and the hosted
responders ack instead of commenting."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.llm.base import LLMRequest, T
from app.llm.groq_client import LLMRateLimited
from app.llm.mock_client import MockLLM
from tests.helpers import auth

pytestmark = pytest.mark.integration


class DownLLM(MockLLM):
    """Every call fails as if the provider were rate limiting us after all retries."""

    def complete(self, request: LLMRequest[T]) -> T:
        self.calls.append(request)
        raise LLMRateLimited("provider unavailable (test)")


@pytest.fixture
def mock_llm() -> MockLLM:  # overrides the conftest fixture for this module
    return DownLLM()


def test_post_is_routed_and_delivered_when_every_llm_call_fails(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int], mock_llm: MockLLM
) -> None:
    key = seeded["swiggy"]
    resp = client.post(
        "/v1/posts", json={"text": "5% off all deliveries on Diwali", "type": "offer"},
        headers=auth(key),
    )  # fmt: skip
    assert resp.status_code == 202
    drain()
    pid = resp.json()["post_id"]

    post = client.get(f"/v1/posts/{pid}", headers=auth(key)).json()
    assert post["status"] == "routed"
    assert all(j["status"] == "done" for j in post["jobs"]), post["jobs"]
    assert post["enrichment"]["enricher"] == "rules_fallback"
    assert {"food_delivery", "festive_offers"} <= {
        c["name"] for c in post["enrichment"]["categories"]
    }

    rows = client.get(f"/v1/posts/{pid}/routing", headers=auth(key)).json()["candidates"]
    stages = {r["handle"]: (r["decision"], r["stage"]) for r in rows}
    # Every judge-band candidate was decided by score vs midpoint instead of the judge. (With the
    # hashing embedder the semantic feature is ~0, so here they all land below the midpoint.)
    judged = {h for h, (_, stage) in stages.items() if stage == "judge_fallback"}
    assert {"phonepe", "hdfcbank"} <= judged
    assert not any(stage == "judge" for _, stage in stages.values())
    assert stages["zomato"] == ("filtered", "filter")
    metrics = client.get(f"/v1/posts/{pid}/routing", headers=auth(key)).json()["metrics"]
    assert metrics["judge_errors"] == len(
        judged
    )  # each judge call was attempted, failed, fell back

    # Hosted responders could not decide, so nobody commented; their notifications are acked.
    comments = client.get(f"/v1/posts/{pid}/comments", headers=auth(key)).json()["items"]
    assert comments == []
    assert mock_llm.calls  # the LLM really was asked (and failed)
