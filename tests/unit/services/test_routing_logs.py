"""Status and score mapping for the guide's routing_logs view (no DB)."""

from __future__ import annotations

import pytest

from app.services.routing_logs import guide_status, rerank_score, vector_score


@pytest.mark.parametrize(
    ("status", "source", "expected"),
    [
        ("queued", None, "NOTIFIED"),
        ("delivered", None, "NOTIFIED"),
        ("acked", "acked", "NOTIFIED"),
        ("commented", "commented", "ENGAGED"),
        ("delivered", "ignored", "IGNORED"),
        ("expired", None, "IGNORED"),
        ("failed", None, "FAILED"),
    ],
)
def test_guide_status(status: str, source: str | None, expected: str) -> None:
    assert guide_status(status, source) == expected


def test_rerank_is_judge_confidence_when_the_judge_decided() -> None:
    feats = {"judge": {"relevant": True, "confidence": 0.82}}
    assert rerank_score("judge", 0.31, feats) == 0.82
    assert rerank_score("rule", 0.52, {"judge": None}) == 0.52
    assert rerank_score("judge", 0.31, {"judge": None}) == 0.31  # judge failed: midpoint


def test_vector_score_is_semantic() -> None:
    assert vector_score({"features": {"semantic": 0.4}}) == 0.4
    assert vector_score({}) is None
