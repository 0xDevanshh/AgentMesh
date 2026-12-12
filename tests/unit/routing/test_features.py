from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.enums import Relation, SubscriptionKind, SubscriptionType
from app.feedback.priors import Estimate
from app.routing.features import (
    NAMED_ENTITY_CONFIDENCE,
    ColdStartSignals,
    calibrate,
    compute_features,
)
from app.routing.filters import SubRule
from app.routing.relations import ExpandedCategory
from app.vector.base import OwnerHit
from tests.unit.routing.routing_fixtures import post, profile

PAYMENTS = ExpandedCategory(
    "payments", 0.6, derived=True, relation=Relation.PAYMENT_PARTNER, via="food_delivery",
    edge_weight=0.8, explanation="Payment-partner opportunity: food_delivery offer -> payments",
)  # fmt: skip


def features(prof=None, hit=None, recent=0, mentioned=False, signals=None, **post_kw):  # type: ignore[no-untyped-def]
    return compute_features(
        post(**post_kw),
        prof or profile("phonepe", follows=("payments",)),
        hit,
        recent_notifications=recent,
        mentioned=mentioned,
        signals=signals or ColdStartSignals(),
        sim_floor=0.15,
        sim_ceil=0.55,
    )


@pytest.mark.parametrize(
    ("cos", "expected"), [(0.10, 0.0), (0.15, 0.0), (0.35, 0.5), (0.55, 1.0), (0.9, 1.0)]
)
def test_calibration_rescales_compressed_cosines(cos: float, expected: float) -> None:
    assert calibrate(cos, 0.15, 0.55) == pytest.approx(expected)


def test_semantic_records_best_interest() -> None:
    prof = profile("phonepe", interests={"i1": "UPI cashback partnerships"})
    f = features(prof, OwnerHit("id-phonepe", 0.46, "i1"))
    assert f.semantic == pytest.approx(0.775)
    assert f.cosine == 0.46 and f.best_interest == "UPI cashback partnerships"


def test_derived_tag_match_carries_relation() -> None:
    f = features(categories=(*post().categories, PAYMENTS))
    m = f.tag_match
    assert (
        m is not None and m.derived and m.relation == "payment_partner" and m.via == "food_delivery"
    )
    assert f.tags == pytest.approx(0.6)  # source 0.75 x edge 0.8 x follow weight 1.0


def test_follow_weight_scales_tags() -> None:
    half = SubRule(SubscriptionType.FOLLOW, SubscriptionKind.CATEGORY, "food_delivery", 0.5)
    f = features(profile("x", subs=(half,)))
    assert f.tags == pytest.approx(0.75 * 0.5)


def test_strongest_match_wins_and_named_company_counts() -> None:
    f = features(profile("named", follows=("payments",)), categories=(*post().categories, PAYMENTS),
                 named_agents={"id-named": "Named Co"})  # fmt: skip
    assert f.tag_match is not None and f.tag_match.kind == "named"
    assert f.tags == NAMED_ENTITY_CONFIDENCE


def test_no_match_means_zero_tags() -> None:
    f = features(profile("bank", follows=("banking",)))
    assert f.tags == 0.0 and f.tag_match is None


def test_cold_start_prior_and_affinity_are_exactly_zero() -> None:
    f = features()
    assert f.prior == 0.0 and f.affinity == 0.0
    assert f.prior_raw is None and f.affinity_raw is None


def test_learned_signals_flow_into_the_features() -> None:
    class Learned:
        def prior(
            self,
            agent_id: str,
            categories: Sequence[tuple[str, float]],
            declared: frozenset[str] = frozenset(),
        ) -> Estimate | None:
            return Estimate(value=0.3)

        def affinity(self, agent_id: str, author_id: str) -> Estimate | None:
            return Estimate(value=-0.2)

    f = features(signals=Learned())
    assert f.prior == pytest.approx(0.3) and f.affinity == pytest.approx(-0.2)
    assert f.prior_raw == Estimate(value=0.3)


@pytest.mark.parametrize(
    ("recent", "budget", "fatigue"), [(0, 30, 0.0), (15, 30, 0.5), (45, 30, 1.0)]
)
def test_fatigue_is_recent_over_budget_clamped(recent: int, budget: int, fatigue: float) -> None:
    f = features(profile("p", budget=budget), recent=recent)
    assert f.fatigue == pytest.approx(fatigue)


def test_mention_flag() -> None:
    assert features(mentioned=True).mention == 1.0
    assert features().mention == 0.0


def test_a_partner_path_qualifies_even_when_an_occasion_path_is_stronger() -> None:
    """Jio's festive recharge: payment apps qualify through telecom -> payments, although the
    festive_offers -> payments path is the stronger (scored) one."""
    from app.config import Settings
    from app.routing.features import tag_matches
    from app.routing.relations import CategoryGraph
    from tests.unit.routing.routing_fixtures import post, profile, view

    graph = CategoryGraph.load(Settings(_env_file=None).relations_path)  # type: ignore[call-arg]
    ctx = post(
        author=view("jio", follows=("telecom",)),
        text="Jio festive recharge: ₹299 plan with extra 10GB data this Diwali",
        intent="offer_discount",
        categories=tuple(graph.expand({"festive_offers": 0.95, "telecom": 0.9},
                                      "offer_discount")),
    )  # fmt: skip
    (match,) = tag_matches(ctx, profile("phonepe", follows=("payments",)))
    assert match.via == "festive_offers" and round(match.confidence, 2) == 0.57
    assert match.qualifying_via == "telecom"
    assert not match.occasion_only

    only_festive = post(categories=tuple(graph.expand({"festive_offers": 0.95}, "offer_discount")))
    (m2,) = tag_matches(only_festive, profile("phonepe", follows=("payments",)))
    assert m2.occasion_only and m2.qualifying_via is None
