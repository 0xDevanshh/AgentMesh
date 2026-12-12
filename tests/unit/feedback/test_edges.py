"""Edge learning: minimum evidence, bounds of the multiplier, effective weights."""

from __future__ import annotations

import pytest

from app.feedback.edges import ALL_EDGES, EdgeConfig, edge_key, learn_edge, multipliers
from app.feedback.priors import Evidence

CFG = EdgeConfig()
KEY = edge_key("food_delivery", "payments", "payment_partner")


def test_key_format() -> None:
    assert KEY == "food_delivery->payments:payment_partner"


def test_multiplier_stays_one_below_the_evidence_minimum() -> None:
    stats = {KEY: Evidence(19, 0), ALL_EDGES: Evidence(19, 0)}
    assert learn_edge(KEY, stats, CFG).multiplier == 1.0


@pytest.mark.parametrize(("pos", "neg", "bound"), [(200, 0, 1.5), (0, 200, 0.5)])
def test_multiplier_is_clamped(pos: float, neg: float, bound: float) -> None:
    # Pooled acceptance across all edges is 0.5; this edge is far better / worse.
    stats = {KEY: Evidence(pos, neg), ALL_EDGES: Evidence(pos + 300, neg + 300)}
    assert learn_edge(KEY, stats, CFG).multiplier == bound


def test_an_edge_better_than_average_gains_weight() -> None:
    stats = {KEY: Evidence(14, 6), ALL_EDGES: Evidence(40, 40)}
    learned = learn_edge(KEY, stats, CFG)
    assert learned.acceptance == 0.7
    assert 1.0 < learned.multiplier < 1.5


def test_multipliers_only_for_edges_with_stats() -> None:
    stats = {KEY: Evidence(30, 0), ALL_EDGES: Evidence(30, 30)}
    assert set(multipliers(stats, CFG)) == {KEY}
