"""StatsSignals: learning_stats rows -> the prior / affinity features used by routing."""

from __future__ import annotations

from app.feedback.signals import ALL_AUTHORS, StatsSignals


def test_rows_route_to_the_right_estimates() -> None:
    s = StatsSignals()
    s.add("category", "hdfc", "food_delivery", 8.0, 0.0)
    s.add("category", "", "food_delivery", 8.0, 0.0)
    s.add("author", "hdfc", "swiggy", 4.0, 0.0)
    s.add("author", "", ALL_AUTHORS, 4.0, 0.0)
    prior = s.prior("hdfc", [("food_delivery", 0.8)])
    assert prior is not None and prior.value > 0
    assert prior.parts[0].alpha == 8.0
    other = s.prior("icici", [("food_delivery", 0.8)])
    assert other is not None and other.value == 0.0  # no own evidence: still exactly 0
    aff = s.affinity("hdfc", "swiggy")
    assert aff is not None and aff.value > 0


def test_empty_stats_are_cold_start() -> None:
    s = StatsSignals()
    prior = s.prior("a", [("payments", 1.0)])
    aff = s.affinity("a", "b")
    assert prior is not None and prior.value == 0.0
    assert aff is not None and aff.value == 0.0
