"""Beta engagement prior: cold start is exactly 0, centering, direction and size of updates."""

from __future__ import annotations

import pytest

from app.feedback.priors import (
    BetaConfig,
    Evidence,
    category_prior,
    centered,
    combine,
    estimate_key,
    population_mean,
    posterior_mean,
)

CFG = BetaConfig()


def test_population_mean_starts_at_the_base_rate() -> None:
    assert population_mean(Evidence(), CFG) == pytest.approx(0.3)


def test_cold_start_is_exactly_zero() -> None:
    est = category_prior("a", [("food_delivery", 0.9)], {}, {}, CFG)
    assert est is not None and est.value == 0.0


def test_posterior_uses_prior_strength_k() -> None:
    # Beta(k*m + a, k*(1-m) + b) with k=5, m=0.3, one comment: (1 + 1.5) / (1 + 5)
    assert posterior_mean(Evidence(1, 0), 0.3, CFG) == pytest.approx(2.5 / 6)


def test_strong_positives_raise_and_negatives_lower_the_value() -> None:
    up = estimate_key("c", Evidence(alpha=8, beta=0.6), Evidence(), CFG)
    down = estimate_key("c", Evidence(beta=10), Evidence(), CFG)  # 5 x not_relevant (+2 each)
    assert up.value > 0.4
    assert down.value < -0.6


def test_centering_is_relative_to_the_population() -> None:
    # Everyone engages with this category: matching the population mean is not a signal.
    total = Evidence(alpha=60, beta=40)
    m = population_mean(total, CFG)
    own = Evidence(alpha=6 * m / (1 - m), beta=6)  # posterior == m
    est = estimate_key("c", own, total, CFG)
    assert est.population == pytest.approx(m, abs=1e-4)
    assert est.value == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize(("p", "m", "v"), [(0.65, 0.3, 0.5), (0.15, 0.3, -0.5), (0.3, 0.3, 0.0)])
def test_centered_normalises_by_the_room_on_each_side(p: float, m: float, v: float) -> None:
    assert centered(p, m) == pytest.approx(v)


def test_combine_weights_by_category_confidence() -> None:
    a = estimate_key("x", Evidence(alpha=10), Evidence(), CFG, weight=0.9)
    b = estimate_key("y", Evidence(beta=10), Evidence(), CFG, weight=0.1)
    est = combine([a, b], CFG)
    assert est is not None
    assert est.value == pytest.approx(0.9 * a.value + 0.1 * b.value, abs=1e-4)
    assert combine([], CFG) is None
