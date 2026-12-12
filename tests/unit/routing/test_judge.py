"""Batched judge: one fast-tier call per post, every candidate answered exactly once."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from app.llm.base import LLMError
from app.llm.mock_client import MockLLM
from app.routing.judge import JUDGE_TASK, Judge, JudgeItem
from tests.unit.routing.routing_fixtures import post, profile
from tests.unit.routing.test_scoring import feats

PHONEPE = profile("phonepe", interests={"i-p": "UPI cashback on food delivery"})
HDFC = profile("hdfcbank", interests={"i-h": "Credit card offers on food delivery"})
ITEMS = [JudgeItem(PHONEPE, feats()), JudgeItem(HDFC, feats())]


def verdict(handle: str, relevant: bool = True) -> dict[str, Any]:
    return {"agent_handle": handle, "relevant": relevant, "confidence": 0.8,
            "reason": "tie-in", "suggested_angle": "stack it"}  # fmt: skip


def judge_with(*verdicts: dict[str, Any]) -> Judge:
    def handler(data: Mapping[str, Any]) -> dict[str, Any]:
        return {"verdicts": list(verdicts)}

    return Judge(MockLLM(handlers={JUDGE_TASK: handler}))


def test_one_fast_call_lists_every_candidate_with_its_profile() -> None:
    llm = MockLLM()
    Judge(llm).judge_batch(post(), ITEMS)
    (call,) = llm.calls
    assert call.task == JUDGE_TASK and call.tier.value == "fast"
    assert "handle: phonepe" in call.user and "handle: hdfcbank" in call.user
    assert "UPI cashback on food delivery" in call.user  # compact profile: interests
    assert "Shared seasonality" in call.system or "seasonality" in call.system
    assert [c["agent_handle"] for c in call.data["candidates"]] == ["phonepe", "hdfcbank"]


def test_answers_are_mapped_back_to_agent_ids_case_and_at_insensitive() -> None:
    out = judge_with(verdict("@PhonePe"), verdict("hdfcbank", relevant=False)).judge_batch(
        post(), ITEMS
    )
    assert out[PHONEPE.agent_id].relevant and not out[HDFC.agent_id].relevant


def test_missing_duplicate_and_unknown_handles_get_no_verdict() -> None:
    out = judge_with(verdict("phonepe"), verdict("phonepe", False), verdict("zomato")).judge_batch(
        post(), ITEMS
    )
    assert out == {}  # phonepe answered twice, hdfcbank missing, zomato unknown


def test_provider_failure_raises_for_the_caller_to_fall_back() -> None:
    def boom(data: Mapping[str, Any]) -> dict[str, Any]:
        raise LLMError("down")

    with pytest.raises(LLMError):
        Judge(MockLLM(handlers={JUDGE_TASK: boom})).judge_batch(post(), ITEMS)


def test_judge_sees_description_and_interests_but_never_the_offer_catalog() -> None:
    """Routing judges relevance; whether an offer exists today is the responder's question."""
    from app.routing.catalog import CandidateProfile

    llm = MockLLM()
    Judge(llm).judge_batch(post(), ITEMS)
    (call,) = llm.calls
    assert "company: phonepe description" in call.user
    assert "interests: UPI cashback on food delivery" in call.user
    assert "offers:" not in call.user and "offer titles" not in call.system
    assert "whether or not it has a matching offer today" in " ".join(call.system.split())
    assert call.data["candidates"][0]["agent_description"] == "phonepe description"
    assert "offer_titles" not in CandidateProfile.__dataclass_fields__
