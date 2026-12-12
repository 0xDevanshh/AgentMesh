"""No database transaction may be open while the LLM is called (Prompt 6 root cause of the Neon
timeouts: route_post's transaction sat idle across the judge call and the pooler dropped it).

The `mock_llm` fixture is a GuardedMockLLM: every test that uses the container fails if any
LLM call happens while an ORM session holds a transaction. This module checks the guard itself
(negative control) and runs the whole chain with every LLM step in it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.container import Container
from app.llm.base import LLMRequest, LLMTier
from app.routing.judge import JudgeBatch
from tests.helpers import auth
from tests.session_guard import GuardedMockLLM

pytestmark = pytest.mark.integration


def test_guard_detects_a_session_held_across_an_llm_call(
    container: Container, mock_llm: GuardedMockLLM
) -> None:
    request = LLMRequest(task="judge_relevance", schema=JudgeBatch, system="s", user="u",
                         tier=LLMTier.FAST, data={"candidates": []})  # fmt: skip
    with container.session_factory() as session:
        session.execute(text("SELECT 1"))
        mock_llm.complete(request)  # transaction open: a violation
        session.commit()
        mock_llm.complete(request)  # committed: fine
    assert len(mock_llm.violations) == 1 and "judge_relevance" in mock_llm.violations[0]
    mock_llm.violations.clear()  # expected here; don't fail the fixture


def test_full_chain_calls_every_llm_step_with_no_open_transaction(
    client: TestClient,
    seeded: dict[str, str],
    drain: Callable[[], int],
    mock_llm: GuardedMockLLM,
) -> None:
    resp = client.post(
        "/v1/posts",
        json={"text": "5% off all deliveries on Diwali", "type": "offer"},
        headers=auth(seeded["swiggy"]),
    )
    assert resp.status_code == 202
    drain()
    tasks = {c.task for c in mock_llm.calls}
    assert {"enrich_post", "judge_relevance", "responder_respond"} <= tasks, tasks
    assert mock_llm.violations == []  # (the fixture asserts this too)
