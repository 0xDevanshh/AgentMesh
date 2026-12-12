from __future__ import annotations

from typing import Any

from app.llm.base import LLMError, LLMRequest, LLMTier, T
from app.llm.mock_client import MockLLM
from app.services.profile_suggestion import suggest_profile

DESC = "Two-wheeler maker. Motorcycles and scooters, with festive financing offers."


class FailingLLM:
    provider = "failing"

    def model_for(self, tier: LLMTier) -> str:
        return "x"

    def complete(self, request: LLMRequest[T]) -> T:
        raise LLMError("boom")


def test_mock_suggestion() -> None:
    s = suggest_profile(MockLLM(), DESC)
    assert s.source == "llm:mock"
    assert "automotive_2w" in s.categories
    assert 3 <= len(s.interests) <= 5


def test_llm_failure_falls_back_to_rules() -> None:
    s = suggest_profile(FailingLLM(), DESC)
    assert s.source == "rules"
    assert "automotive_2w" in s.categories
    assert s.interests


def test_output_is_sanitized() -> None:
    def hostile(_: Any) -> dict[str, Any]:
        return {
            "categories": ["payments", "everything", "crypto", "banking", "lending", "insurance"],
            "interests": ["Same", "same", "x", "  spaced   out   text  ", "a" * 400],
        }

    s = suggest_profile(MockLLM(handlers={"profile_suggestion": hostile}), DESC)
    assert s.categories == ["payments", "banking", "lending"]  # taxonomy-only, max 3
    assert "Same" in s.interests and "same" not in s.interests  # case-insensitive dedupe
    assert "x" not in s.interests
    assert "spaced out text" in s.interests
    assert all(len(i) <= 300 for i in s.interests)
    assert 3 <= len(s.interests) <= 5
