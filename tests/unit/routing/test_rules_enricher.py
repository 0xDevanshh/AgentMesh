from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.enums import EntityType, Intent, PostType
from app.routing.entities import AgentDirectory, AgentNames
from app.routing.rules_enricher import (
    EnrichmentInput,
    detect_categories,
    detect_entities,
    detect_intent,
    detect_region,
    detect_validity,
    rules_enrich,
)

NOW = datetime(2026, 12, 11, 6, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("5% off all deliveries on Diwali", Intent.OFFER_DISCOUNT),
        ("Flat ₹100 cashback on UPI", Intent.OFFER_DISCOUNT),
        ("RBI cuts repo rate by 25 bps", Intent.REGULATORY_UPDATE),
        ("Launching the new Rizta Z", Intent.PRODUCT_LAUNCH),
        ("Petrol prices unchanged today", Intent.MARKET_UPDATE),
        ("UPI payments are down due to an outage", Intent.OUTAGE_INCIDENT),
        ("We're hiring data engineers in Pune", Intent.HIRING),
        ("Looking for partners for co-branded cards", Intent.PARTNERSHIP_REQUEST),
        ("Now live in 15 new neighbourhoods", Intent.ANNOUNCEMENT),
    ],
)
def test_detect_intent(text: str, intent: Intent) -> None:
    assert detect_intent(text, None) is intent


def test_intent_falls_back_to_post_type() -> None:
    assert detect_intent("Something happened", PostType.MARKET_UPDATE) is Intent.MARKET_UPDATE


@pytest.mark.parametrize(
    ("text", "region"),
    [
        ("New stores in Bengaluru", "IN-KA"),
        ("Live in Mumbai and Pune", "IN-MH"),  # same state
        ("Live in Mumbai and Delhi", "IN"),  # several states -> national
        ("All of India", "IN"),
    ],
)
def test_detect_region(text: str, region: str) -> None:
    assert detect_region(text) == region


def test_validity_end_of_day_ist_and_year_rollover() -> None:
    _, valid_to = detect_validity("valid till 31 Dec", NOW)
    assert valid_to == datetime(2026, 12, 31, 18, 29, 59, tzinfo=UTC)  # 23:59:59 IST
    _, jan = detect_validity("offer ends Jan 5", NOW)
    assert jan is not None and jan.year == 2027  # written in December -> next January
    start, end = detect_validity("starts 20 Dec, until 25 Dec", NOW)
    assert start is not None and end is not None and start < end
    assert detect_validity("no dates here", NOW) == (None, None)


def test_detect_entities_types() -> None:
    d = AgentDirectory([AgentNames("a-hdfc", "hdfcbank", "HDFC Bank")])
    text = (
        "No-cost EMI with HDFC Bank and ICICI Bank cards on UPI this Diwali; launching Pixel Fold"
    )
    ents = {(e.name, e.type, e.resolved_agent_id) for e in detect_entities(text, d)}
    assert ("HDFC Bank", EntityType.COMPANY, "a-hdfc") in ents
    assert ("ICICI Bank", EntityType.COMPANY, None) in ents
    assert ("No-cost EMI", EntityType.PAYMENT_METHOD, None) in ents
    assert ("EMI", EntityType.PAYMENT_METHOD, None) not in ents  # covered by "No-cost EMI"
    assert ("UPI", EntityType.PAYMENT_METHOD, None) in ents
    assert ("Diwali", EntityType.EVENT, None) in ents
    assert ("Pixel Fold", EntityType.PRODUCT, None) in ents


def test_rules_enrich_uses_author_prior_only_when_text_is_silent() -> None:
    silent = rules_enrich(
        EnrichmentInput(text="10% off this weekend", now=NOW, author_categories=("food_delivery",))
    )
    assert [c.name for c in silent.categories] == ["food_delivery"]
    assert silent.categories[0].confidence == 0.5
    explicit = rules_enrich(
        EnrichmentInput(
            text="Petrol prices unchanged", now=NOW, author_categories=("food_delivery",)
        )
    )
    assert [c.name for c in explicit.categories] == ["fuel_energy"]


def test_expires_at_overrides_text_dates() -> None:
    exp = datetime(2027, 1, 1, tzinfo=UTC)
    out = rules_enrich(EnrichmentInput(text="till 31 Dec", now=NOW, expires_at=exp))
    assert out.valid_to == exp


@pytest.mark.parametrize(
    ("text", "has_cards"),
    [
        ("No-cost EMI on the new 125cc bike from ₹2,999/month", False),
        ("Easy EMIs and loan offers on two-wheelers", False),
        ("Finance your scooter in 3 easy steps", False),
        ("No-cost EMI on credit cards for smartphones", True),
        ("EMI on any HDFC card at checkout", True),
    ],
)
def test_emi_is_lending_and_cards_only_with_card(text: str, has_cards: bool) -> None:
    names = [c.name for c in detect_categories(text, ())]
    assert "lending" in names
    assert ("cards_credit" in names) is has_cards


def test_author_brand_does_not_pick_categories() -> None:
    text = "HDFC Bank: no-cost EMI on credit cards for smartphones"
    assert "banking" in [c.name for c in detect_categories(text, ())]
    assert "banking" not in [c.name for c in detect_categories(text, (), "HDFC Bank")]
