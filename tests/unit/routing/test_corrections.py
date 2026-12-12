"""Deterministic post-enrichment corrections (app/routing/corrections.py)."""

from __future__ import annotations

from app.config import Settings
from app.routing.corrections import AUTHOR_OWNED, DOWN_PAYMENT, author_owned_categories, correct
from app.routing.relations import CategoryGraph, ExpandedCategory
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


def test_p60_payment_apps_do_not_match_amazon_pay() -> None:
    """Eval p60: Amazon India's "Amazon Pay users get 5% back on Jio prepaid recharges".
    Payments describes the post, but followers of payments are Amazon Pay's competitors, not
    partners: no tag match, no tag-index candidacy, and no derived payments path either
    (a direct category always wins over a derived copy)."""
    from app.routing.features import tag_matches
    from tests.unit.routing.routing_fixtures import post, profile, view

    text = "Amazon Pay users get 5% back on Jio prepaid recharges"
    data, fixes = correct(
        enrichment(ecommerce=0.9, festive_offers=0.85, payments=0.8), text,
        ("Amazon India", "amazonindia"),
    )  # fmt: skip
    owned = author_owned_categories(f.as_dict() for f in fixes)
    cats = GRAPH.expand(names(data), "offer_discount", no_expand=owned)
    ctx = post(author=view("amazonindia", follows=("ecommerce",)), text=text,
               intent="offer_discount", categories=tuple(cats))  # fmt: skip
    pay = {c.name: c for c in ctx.categories}["payments"]
    assert pay.author_owned and not pay.derived
    assert "payments" not in {c.name for c in ctx.matchable_categories}

    phonepe = profile("phonepe", follows=("payments",))
    hdfc = profile("hdfcbank", follows=("cards_credit",))
    assert tag_matches(ctx, phonepe) == []
    assert [m.value for m in tag_matches(ctx, hdfc)] == ["cards_credit"]  # card partner stays


def test_author_owned_category_does_not_make_tag_candidates() -> None:
    from app.routing.candidates import generate_candidates
    from tests.unit.routing.routing_fixtures import post
    from tests.unit.routing.test_candidates import cfg, setup

    catalog, index = setup()  # phonepe follows payments
    pay = ExpandedCategory("payments", 0.8, author_owned=True)
    owned = generate_candidates(post(categories=(pay,)), catalog, index, cfg(100))
    plain = generate_candidates(post(categories=(ExpandedCategory("payments", 0.8),)), catalog,
                                index, cfg(100))  # fmt: skip
    assert "id-phonepe" in {c.agent_id for c in plain.candidates}
    assert "id-phonepe" not in {c.agent_id for c in owned.candidates}
