"""Realistic Indian-market posts with labelled expectations (data/eval/enrichment_cases.jsonl).

Runs both paths: the mock LLM and the rules fallback. `make eval` will reuse the same file.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from app.embeddings.hashing import HashingEmbedder
from app.enums import EnrichmentPath, PostType
from app.llm.base import LLMError, LLMRequest, LLMTier, T
from app.llm.mock_client import MockLLM
from app.routing.enrichment import Enricher, EnrichmentOutcome
from app.routing.entities import AgentDirectory, AgentNames
from app.routing.rules_enricher import EnrichmentInput
from tests.helpers import load_enrichment_cases

NOW = datetime(2026, 12, 11, tzinfo=UTC)
CASES = load_enrichment_cases()
DIRECTORY = AgentDirectory(
    [
        AgentNames("a-bajajauto", "bajajauto", "Bajaj Auto", ("Bajaj",)),
        AgentNames("a-hdfcbank", "hdfcbank", "HDFC Bank", ("HDFC",)),
        AgentNames("a-swiggy", "swiggy", "Swiggy"),
        AgentNames("a-phonepe", "phonepe", "PhonePe"),
    ]
)


class DownLLM:
    provider = "down"

    def model_for(self, tier: LLMTier) -> str:
        return "down"

    def complete(self, request: LLMRequest[T]) -> T:
        raise LLMError("provider unavailable")


def run(case: dict[str, Any], llm: Any) -> EnrichmentOutcome:
    a = case["author"]
    return Enricher(llm, HashingEmbedder()).enrich(
        EnrichmentInput(
            text=case["text"],
            now=NOW,
            post_type=PostType(case["type"]) if case.get("type") else None,
            author_handle=a["handle"],
            author_display_name=a["display_name"],
            author_categories=tuple(a["categories"]),
            directory=DIRECTORY,
        )
    )


def test_fixture_has_about_ten_cases() -> None:
    assert len(CASES) >= 10
    assert len({c["id"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("path", ["mock_llm", "rules_fallback"])
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_enrichment_case(case: dict[str, Any], path: str) -> None:
    out = run(case, MockLLM() if path == "mock_llm" else DownLLM())
    expected_path = EnrichmentPath.LLM if path == "mock_llm" else EnrichmentPath.RULES_FALLBACK
    assert out.path is expected_path
    data = out.data
    cats = [c.name for c in data.categories]

    assert set(case["expected_categories"]) <= set(cats), cats
    assert not set(case.get("forbidden_categories", [])) & set(cats), cats
    topical = [c for c in cats if c != "festive_offers"]  # festive is added on top of max 3
    assert len(topical) <= case.get("max_categories", 3)
    assert data.intent is not None and data.intent.value == case["expected_intent"]
    if "expected_region" in case:
        assert data.region == case["expected_region"]
    if case.get("expect_valid_to"):
        assert data.valid_to is not None
    got = {(e.name, e.type.value) for e in data.entities}
    for ent in case.get("expected_entities", []):
        assert (ent["name"], ent["type"]) in got, got
    for handle in case.get("must_not_resolve_to", []):
        assert f"a-{handle}" not in {e.resolved_agent_id for e in data.entities}
