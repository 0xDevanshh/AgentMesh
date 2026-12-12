"""Deterministic angles for notifications the judge didn't decide (rule stage, mentions)."""

from __future__ import annotations

from app.routing.angles import RELATION_TEMPLATES, deterministic_angle
from app.routing.features import TagMatch


def derived(relation: str, via: str = "food_delivery", value: str = "payments") -> TagMatch:
    return TagMatch("category", value, 0.6, 1.0, derived=True, relation=relation, via=via,
                    edge_weight=0.8)  # fmt: skip


def test_payment_partner_uses_the_relation_template() -> None:
    angle = deterministic_angle(
        derived("payment_partner"), author="Swiggy", intent="offer_discount"
    )
    assert angle == "Stack a payments offer on Swiggy's food delivery offer"


def test_every_relation_has_a_template_that_renders() -> None:
    for relation in RELATION_TEMPLATES:
        angle = deterministic_angle(derived(relation), author="Bajaj Auto", intent="product_launch")
        assert "Bajaj Auto" in angle and "{" not in angle and len(angle) <= 200


def test_direct_category_mention_and_fallback_always_give_an_angle() -> None:
    direct = TagMatch("category", "payments", 0.6, 1.0)
    assert deterministic_angle(direct, author="Swiggy", intent="offer_discount")
    assert "named you" in deterministic_angle(None, author="Swiggy", intent=None, mentioned=True)
    assert deterministic_angle(None, author="Swiggy", intent=None)  # never empty
