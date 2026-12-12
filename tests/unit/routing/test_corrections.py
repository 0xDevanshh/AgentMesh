"""Deterministic post-enrichment corrections (app/routing/corrections.py)."""

from __future__ import annotations

from app.config import Settings
from app.routing.corrections import AUTHOR_OWNED, DOWN_PAYMENT, author_owned_categories, correct
from app.routing.relations import CategoryGraph
from app.schemas.post import CategoryScore, LLMEnrichment

GRAPH = CategoryGraph.load(Settings(_env_file=None).relations_path)  # type: ignore[call-arg]


def enrichment(**cats: float) -> LLMEnrichment:
    return LLMEnrichment(
        categories=[CategoryScore(name=n, confidence=c) for n, c in cats.items()],
        summary="s",
    )


def names(data: LLMEnrichment) -> dict[str, float]:
    return {c.name: c.confidence for c in data.categories}


def test_down_payment_alone_is_lending_not_payments() -> None:
    text = "Own a Pulsar with ₹9,999 down payment and EMI through partner banks"
    data, fixes = correct(enrichment(automotive_2w=0.95, payments=0.85), text, ("Bajaj Auto",))
    assert names(data) == {"automotive_2w": 0.95, "lending": 0.85}
    assert [f.kind for f in fixes] == [DOWN_PAYMENT]
    assert fixes[0].as_dict()["category"] == "payments"


def test_down_payment_keeps_payments_when_there_is_other_payment_evidence() -> None:
    text = "₹5,000 off the down payment when you pay via UPI"
    data, fixes = correct(enrichment(automotive_2w=0.9, payments=0.8), text, ("Bajaj Auto",))
    assert "payments" in names(data) and fixes == []


def test_existing_lending_keeps_the_higher_confidence() -> None:
    data, _ = correct(enrichment(payments=0.6, lending=0.9), "Zero down payment", ("Ola",))
    assert names(data) == {"lending": 0.9}


def test_author_own_payment_product_keeps_payments_but_marks_it() -> None:
    text = "Amazon Pay users get 5% back on Jio prepaid recharges"
    data, fixes = correct(
        enrichment(ecommerce=0.9, payments=0.8), text, ("Amazon India", "amazonindia")
    )
    assert names(data) == {"ecommerce": 0.9, "payments": 0.8}  # unchanged
    assert [(f.kind, f.category) for f in fixes] == [(AUTHOR_OWNED, "payments")]
    assert "Amazon Pay" in fixes[0].detail


def test_another_companys_payment_product_is_not_author_owned() -> None:
    text = "Get 10% off when you pay with PhonePe UPI"
    _, fixes = correct(
        enrichment(ecommerce=0.9, payments=0.8), text, ("Amazon India", "amazonindia")
    )
    assert fixes == []


def test_author_owned_payments_derives_nothing_in_the_graph() -> None:
    fixes = [{"kind": AUTHOR_OWNED, "category": "payments", "detail": "Amazon Pay"}]
    owned = author_owned_categories(fixes)
    assert owned == {"payments"}
    # festive_offers -> payments exists; a direct, author-owned category is never a source
    cats = GRAPH.expand({"payments": 0.8, "ecommerce": 0.9}, "offer_discount", no_expand=owned)
    assert {c.name: c.derived for c in cats}["payments"] is False
    assert all(c.via != "payments" for c in cats if c.derived)
    assert author_owned_categories(None) == frozenset()
    # a category with outgoing edges really stops deriving when it is author-owned
    assert any(c.derived for c in GRAPH.expand({"ecommerce": 0.9}, "offer_discount"))
    blocked = GRAPH.expand({"ecommerce": 0.9}, "offer_discount", no_expand=frozenset({"ecommerce"}))
    assert [c.name for c in blocked] == ["ecommerce"]
