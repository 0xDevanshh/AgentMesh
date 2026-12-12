from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.enums import Relation
from app.routing.relations import CategoryGraph, RelationsError
from app.routing.taxonomy import CATEGORY_IDS

GRAPH = CategoryGraph.load(Settings(_env_file=None).relations_path)  # type: ignore[call-arg]


def write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "rel.yaml"
    p.write_text(body)
    return p


EDGE = (
    "  - {{from_category: {f}, intents: {i}, to_category: {t}, weight: {w}, "
    "relation: payment_partner, explanation: '{e}'}}\n"
)


def one_edge(tmp_path: Path, f: str = "food_delivery", i: str = "[offer_discount]",
             t: str = "payments", w: str = "0.8", e: str = "{from} -> {to}") -> Path:  # fmt: skip
    return write(tmp_path, "version: 1\nedges:\n" + EDGE.format(f=f, i=i, t=t, w=w, e=e))


def test_shipped_graph_is_valid_and_sized() -> None:
    assert 25 <= len(GRAPH.edges) <= 40
    for e in GRAPH.edges:
        assert e.from_category in CATEGORY_IDS and e.to_category in CATEGORY_IDS


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"f": "crypto"}, "unknown taxonomy category"),
        ({"t": "food_delivery"}, "self-loop"),
        ({"w": "1.5"}, "less than or equal to 1"),
        ({"i": "[buy_now]"}, "intents"),
        ({"e": "{who} -> {to}"}, "bad template"),
    ],
)
def test_invalid_edges_fail_at_load(tmp_path: Path, kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(RelationsError, match=message):
        CategoryGraph.load(one_edge(tmp_path, **kwargs))


def test_duplicate_edges_rejected(tmp_path: Path) -> None:
    body = (
        "version: 1\nedges:\n"
        + EDGE.format(f="food_delivery", i="any", t="payments", w=0.5, e="x {to}")
        + EDGE.format(f="food_delivery", i="any", t="payments", w=0.6, e="y {to}")
    )
    with pytest.raises(RelationsError, match="both map"):
        CategoryGraph.load(write(tmp_path, body))


def test_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(RelationsError, match="not found"):
        CategoryGraph.load(tmp_path / "nope.yaml")


def test_expand_derives_partners_with_confidence_times_weight() -> None:
    cats = {c.name: c for c in GRAPH.expand({"food_delivery": 0.75}, "offer_discount")}
    pay = cats["payments"]
    assert pay.derived and pay.relation is Relation.PAYMENT_PARTNER and pay.via == "food_delivery"
    assert pay.confidence == pytest.approx(0.75 * 0.8)
    assert pay.explanation == "Payment-partner opportunity: food_delivery offer -> payments"
    assert cats["cards_credit"].confidence == pytest.approx(0.75 * 0.7)


def test_intent_gates_edges() -> None:
    names = {c.name for c in GRAPH.expand({"food_delivery": 0.75}, "hiring")}
    assert names == {"food_delivery"}


def test_direct_category_always_wins_over_derived() -> None:
    cats = GRAPH.expand({"food_delivery": 0.75, "payments": 0.4}, "offer_discount")
    pay = [c for c in cats if c.name == "payments"]
    assert len(pay) == 1 and not pay[0].derived and pay[0].confidence == 0.4


def test_best_edge_wins_when_two_sources_derive_the_same_category() -> None:
    cats = GRAPH.expand({"food_delivery": 0.75, "festive_offers": 0.8}, "offer_discount")
    pay = next(c for c in cats if c.name == "payments")
    assert pay.via == "food_delivery"  # 0.75 * 0.8 = 0.60 beats 0.8 * 0.6 = 0.48


def test_one_hop_only() -> None:
    # automotive_2w launch -> lending; lending -> banking exists only for rate updates, and no
    # second hop is taken anyway.
    names = {c.name for c in GRAPH.expand({"automotive_2w": 0.75}, "product_launch")}
    assert names == {"automotive_2w", "lending", "insurance"}


def test_direct_first_then_derived_sorted() -> None:
    cats = GRAPH.expand({"food_delivery": 0.75, "festive_offers": 0.8}, "offer_discount")
    flags = [c.derived for c in cats]
    assert flags == sorted(flags)  # all direct before any derived
    derived = [c.confidence for c in cats if c.derived]
    assert derived == sorted(derived, reverse=True)


def test_expand_keeps_every_path_strongest_first() -> None:
    """Jio's Diwali recharge reaches payments through festive_offers AND telecom."""
    cats = {c.name: c for c in GRAPH.expand({"festive_offers": 0.95, "telecom": 0.9},
                                            "offer_discount")}  # fmt: skip
    pay = cats["payments"]
    assert pay.via == "festive_offers"  # the strongest path is still the one scored
    assert pay.vias == ("festive_offers", "telecom")
    assert [round(c, 2) for _, _, c in pay.paths] == [0.57, 0.54]
    assert pay.as_dict()["paths"][1]["via"] == "telecom"
