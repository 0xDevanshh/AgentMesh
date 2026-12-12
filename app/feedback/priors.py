"""Beta-smoothed engagement estimates, centered on the population so cold start is exactly 0.

For a key (an agent's category, or an agent's author) with outcome evidence (a, b):

    m          = population mean: pooled evidence of every agent for that key, smoothed
                 toward `base_rate` with strength k0      m = (A + k0 * base) / (A + B + k0)
    posterior  = Beta(k*m + a, k*(1-m) + b) mean          p = (a + k*m) / (a + b + k)
    value      = (p - m) / (1 - m)  if p >= m             in [-1, 1]
                 (p - m) / m        if p <  m

With no evidence p == m, so the feature is exactly 0 (cold start changes nothing). The raw
difference p - m is normalized by the room on that side so a clear signal can actually move a
score: with m = 0.3, an agent that commented 8 / 10 times has p = 0.63 and value +0.48, one
that said not_relevant 5 times has p = 0.10 and value -0.67 (raw differences would be +0.33 and
-0.20, too small next to semantic and tag features). Both numbers are in the routing trace.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BetaConfig:
    prior_strength: float = 5.0  # k: pseudo-observations behind the population mean
    base_rate: float = 0.3  # population mean before any data
    population_strength: float = 20.0  # k0: how fast the population mean moves off base_rate


@dataclass(frozen=True)
class Evidence:
    alpha: float = 0.0
    beta: float = 0.0


def population_mean(total: Evidence, cfg: BetaConfig) -> float:
    return (total.alpha + cfg.population_strength * cfg.base_rate) / (
        total.alpha + total.beta + cfg.population_strength
    )


def posterior_mean(own: Evidence, population: float, cfg: BetaConfig) -> float:
    k = cfg.prior_strength
    return (own.alpha + k * population) / (own.alpha + own.beta + k)


def centered(posterior: float, population: float) -> float:
    if posterior >= population:
        room = 1.0 - population
        return 0.0 if room <= 0 else min(1.0, (posterior - population) / room)
    return 0.0 if population <= 0 else max(-1.0, (posterior - population) / population)


@dataclass(frozen=True)
class KeyEstimate:
    key: str
    alpha: float
    beta: float
    population: float
    posterior: float
    value: float
    weight: float = 1.0  # e.g. the category's confidence in the post


@dataclass(frozen=True)
class Estimate:
    """A learned feature and everything it was computed from (stored in the routing trace)."""

    value: float  # centered, in [-1, 1]
    parts: list[KeyEstimate] = field(default_factory=list)
    prior_strength: float = 5.0


def estimate_key(key: str, own: Evidence, total: Evidence, cfg: BetaConfig,
                 weight: float = 1.0) -> KeyEstimate:  # fmt: skip
    m = population_mean(total, cfg)
    p = posterior_mean(own, m, cfg)
    return KeyEstimate(key, own.alpha, own.beta, round(m, 4), round(p, 4), centered(p, m), weight)


def combine(parts: Sequence[KeyEstimate], cfg: BetaConfig) -> Estimate | None:
    """Weighted mean of the per-key values; None when there is nothing to combine."""
    total = sum(p.weight for p in parts)
    if not parts or total <= 0:
        return None
    value = sum(p.value * p.weight for p in parts) / total
    return Estimate(round(value, 4), list(parts), cfg.prior_strength)


def category_prior(
    agent_id: str,
    categories: Sequence[tuple[str, float]],
    own: Mapping[tuple[str, str], Evidence],
    totals: Mapping[str, Evidence],
    cfg: BetaConfig,
) -> Estimate | None:
    """Engagement prior of `agent_id` for a post with these (category, confidence) pairs."""
    parts = [
        estimate_key(c, own.get((agent_id, c), Evidence()), totals.get(c, Evidence()), cfg, w)
        for c, w in categories
    ]
    return combine(parts, cfg)
