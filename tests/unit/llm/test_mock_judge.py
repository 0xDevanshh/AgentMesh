"""The deterministic mock judge: category match AND interest overlap, with a built reason."""

from __future__ import annotations

from typing import Any

from app.llm.mock_judge import content_terms, judge_relevance

DERIVED = {"kind": "category", "value": "payments", "derived": True,
           "relation": "payment_partner", "via": "food_delivery"}  # fmt: skip


def data(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "post_text": "5% off all deliveries on Diwali",
        "post_summary": "Swiggy (offer discount): 5% off all deliveries on Diwali",
        "occasion": "diwali",
        "post_categories": ["food_delivery", "festive_offers"],
        "post_category_names": ["Food delivery", "Festive & sale-season offers"],
        "agent_display_name": "PhonePe",
        "agent_interests": ["UPI cashback co-promotions on food delivery, travel and shopping"],
        "match": DERIVED,
    }
    base.update(kw)
    return base


def test_relevant_with_match_and_overlap_builds_reason_and_angle() -> None:
    out = judge_relevance(data())
    assert out["relevant"] is True
    assert "payment-partner tie-in (food_delivery -> payments)" in out["reason"].lower()
    assert "delivery, food" in out["reason"]
    assert out["suggested_angle"] == (
        "Offer extra cashback when customers pay with PhonePe on this Diwali food delivery offer"
    )


def test_no_match_is_not_relevant_even_with_overlap() -> None:
    out = judge_relevance(data(match=None))
    assert out["relevant"] is False and out["suggested_angle"] == ""


def test_match_without_interest_overlap_is_not_relevant() -> None:
    out = judge_relevance(data(agent_interests=["Two-wheeler loans"]))
    assert out["relevant"] is False and "none of PhonePe's interests" in out["reason"]


def test_festival_and_promo_words_do_not_count_as_overlap() -> None:
    # A marketplace whose only overlap is "Diwali sale offers" is not a partner.
    out = judge_relevance(data(agent_interests=["Diwali sale offers and festive discounts"]))
    assert out["relevant"] is False


def test_deterministic() -> None:
    assert judge_relevance(data()) == judge_relevance(data())


def test_terms_are_stemmed_and_filtered() -> None:
    assert content_terms(["Deliveries of the launches", "food_delivery"]) == {"delivery", "food"}
