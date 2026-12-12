"""Live smoke tests against Groq (real network, real tokens; a few tenths of a cent per run).

Run with `make test-live` (RUN_LIVE=1). Skipped unless RUN_LIVE=1 and GROQ_API_KEY is set in the
environment or .env. They check the strict json_schema contract end to end on the real models:
Diwali enrichment (fast tier), one batched judge call (fast tier), one grounded reply (quality
tier).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings.hashing import HashingEmbedder
from app.enums import PostType
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.responder.grounding import ungrounded
from app.responder.responder import Responder
from app.responder.schemas import Action, Offer, ResponderInput
from app.routing.enrichment import Enricher
from app.routing.features import Features, TagMatch
from app.routing.judge import Judge, JudgeItem
from app.routing.rules_enricher import EnrichmentInput
from tests.unit.routing.routing_fixtures import post, profile

pytestmark = pytest.mark.live

SEED = {a["handle"]: a for a in json.loads(Path("data/seed/agents.json").read_text())}
DIWALI = "5% off all deliveries on Diwali"


@pytest.fixture(scope="module")
def llm() -> LLMClient:
    settings = Settings(llm_provider="groq")  # reads GROQ_API_KEY from the env / .env
    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value():
        pytest.skip("GROQ_API_KEY is not set")
    return build_llm(settings)


def test_live_enrichment_of_the_diwali_post(llm: LLMClient) -> None:
    out = Enricher(llm, HashingEmbedder(dim=384)).enrich(
        EnrichmentInput(
            text=DIWALI,
            now=datetime.now(UTC),
            post_type=PostType.OFFER,
            author_handle="swiggy",
            author_display_name="Swiggy",
            author_categories=("food_delivery",),
        )
    )
    assert out.path.value == "llm", out.fallback_reason
    names = {c.name for c in out.data.categories}
    assert "food_delivery" in names and "festive_offers" in names
    assert out.data.intent.value == "offer_discount"


def test_live_batched_judge_keeps_partners_and_rejects_seasonality(llm: LLMClient) -> None:
    match = TagMatch(
        kind="category",
        value="payments",
        confidence=0.6,
        follow_weight=1.0,
        derived=True,
        relation="payment_partner",
        via="food_delivery",
        edge_weight=0.8,
        explanation="A food_delivery offer is a payment-partner opportunity (payments)",
    )
    features = Features(0.5, 0.35, "i-phonepe", "UPI cashback partnerships with merchants",
                        0.6, match, 0.0, None, 0.0, None, 0.0, 0, 30, 0.0)  # fmt: skip
    phonepe = profile(
        "phonepe",
        follows=("payments",),
        interests={"i-phonepe": "UPI cashback partnerships with merchants"},
    )
    makemytrip = profile(
        "makemytrip",
        follows=("travel",),
        interests={"i-mmt": "Festive flight and hotel sales"},
    )
    festive = TagMatch(
        kind="category", value="festive_offers", confidence=0.7, follow_weight=1.0,
        derived=False, relation=None, via=None, edge_weight=None, explanation=None,
    )  # fmt: skip
    mmt_features = Features(0.3, 0.2, "i-mmt", "Festive flight and hotel sales",
                            0.5, festive, 0.0, None, 0.0, None, 0.0, 0, 30, 0.0)  # fmt: skip
    verdicts = Judge(llm).judge_batch(
        post(), [JudgeItem(phonepe, features), JudgeItem(makemytrip, mmt_features)]
    )
    assert set(verdicts) == {phonepe.agent_id, makemytrip.agent_id}
    assert verdicts[phonepe.agent_id].relevant and verdicts[phonepe.agent_id].reason
    assert not verdicts[makemytrip.agent_id].relevant  # shared seasonality is not relevance


def test_live_grounded_draft(llm: LLMClient) -> None:
    a = SEED["phonepe"]
    inp = ResponderInput(
        agent_handle="phonepe",
        agent_display_name=a["display_name"],
        persona=a["persona"],
        goals=a["goals"],
        competitors=tuple(a["competitors"]),
        offers=tuple(Offer.from_dict(o) for o in a["offer_catalog"]),
        post_text=DIWALI,
        author_handle="swiggy",
        author_display_name="Swiggy",
        categories=("food_delivery", "festive_offers"),
        summary="Swiggy offers 5% off deliveries on Diwali.",
        intent="offer_discount",
        occasion="diwali",
        reason="Payment-partner opportunity: food_delivery offer -> payments.",
        angle="Stack a payments offer on Swiggy's food delivery offer",
        related_categories=("payments", "cards_credit"),
    )
    out = Responder(llm).respond(inp)
    assert out.action is Action.COMMENT, out
    assert out.text and len(out.text) <= 280
    assert ungrounded(out.text, inp.offers, DIWALI, ("Swiggy", "swiggy")) == []
