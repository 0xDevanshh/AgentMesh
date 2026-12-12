"""Beta relevance prior: cold start is exactly 0, centering, direction and size of updates."""

from __future__ import annotations

import random
import statistics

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
    sample_value,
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


# ---------- weak negatives, the declared-interest floor ----------


def test_weak_negatives_weigh_little() -> None:
    est = estimate_key("c", Evidence(weak=10), Evidence(), CFG)  # 10 ignores, weight 0.1 each
    assert -0.2 < est.value < 0  # one strong negative alone is about -0.29
    assert est.weak == 10


def test_floor_holds_under_fifty_ignores_for_a_declared_category() -> None:
    fifty = Evidence(weak=50)
    plain = estimate_key("c", fifty, Evidence(), CFG)
    declared = estimate_key("c", fifty, Evidence(), CFG, declared=True)
    assert plain.value < -0.3
    assert declared.value == pytest.approx(CFG.floor) and declared.floor_applied


def test_floor_does_not_stop_strong_negatives() -> None:
    explicit = Evidence(beta=6, weak=50)  # 3 x not_relevant + 50 ignores
    est = estimate_key("c", explicit, Evidence(), CFG, declared=True)
    strong_only = estimate_key("c", Evidence(beta=6), Evidence(), CFG)
    assert est.value == pytest.approx(strong_only.value) and est.value < CFG.floor
    assert est.floor_applied  # weak negatives were ignored below the strong-only value


def test_floor_never_touches_a_value_above_it() -> None:
    est = estimate_key("c", Evidence(alpha=3, weak=5), Evidence(), CFG, declared=True)
    assert est.value > 0 and not est.floor_applied


# ---------- Thompson sampling ----------


def _spread(own: Evidence, n: int = 1000, seed: int = 3) -> list[float]:
    est = combine([estimate_key("c", own, Evidence(), CFG)], CFG)
    assert est is not None
    rng = random.Random(seed)
    return [sample_value(est, rng, CFG) for _ in range(n)]


def test_sampling_is_deterministic_with_a_fixed_seed() -> None:
    assert _spread(Evidence(alpha=1)) == _spread(Evidence(alpha=1))
    assert _spread(Evidence(alpha=1), seed=4) != _spread(Evidence(alpha=1))


def test_uncertain_agents_spread_more_than_well_known_ones() -> None:
    new, known = _spread(Evidence()), _spread(Evidence(alpha=30, beta=140))
    assert statistics.pstdev(new) > 3 * statistics.pstdev(known)
    # A cold-start draw clears +0.3 (enough to cross from the gray zone) far more often.
    assert sum(v > 0.3 for v in new) > 10 * max(1, sum(v > 0.3 for v in known))
