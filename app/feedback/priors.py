"""Beta-smoothed relevance estimates, centered on the population so cold start is exactly 0.

For a key (an agent's category, or an agent's author) with evidence (a, b, w):
    a, b       = strong evidence (+1 per strong positive, +2 per strong negative)
    w          = count of weak negatives (ignored notifications); weighted by `weak_weight`
    m          = population mean: pooled evidence of every agent for that key, smoothed
                 toward `base_rate` with strength k0      m = (A + k0 * base) / (A + B' + k0)
    posterior  = Beta(a + k*m, b' + k*(1-m)) mean          p = (a + k*m) / (a + b' + k)
                 with b' = b + weak_weight * w
    value      = (p - m) / (1 - m)  if p >= m             in [-1, 1]
                 (p - m) / m        if p <  m

With no evidence p == m, so the feature is exactly 0 (cold start changes nothing). The raw
difference p - m is normalized by the room on that side so a clear signal can move a score.

Declared-interest floor: for a category the agent declared (subscribes to it, or one of its
interests matches the post closely), weak negatives alone can't take the value below `floor`
(-0.03): value = max(value, min(value_strong_only, floor)). Only explicit feedback (strong
negatives) pushes it lower. Explicit beats implicit.

`sample_value` draws p from the same Beta instead of taking its mean (Thompson sampling for
exploration): uncertain keys (little evidence) spread widely, well-known keys barely move.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BetaConfig:
    prior_strength: float = 5.0  # k: pseudo-observations behind the population mean
    base_rate: float = 0.3  # population mean before any data
    population_strength: float = 20.0  # k0: how fast the population mean moves off base_rate
    weak_weight: float = 0.1  # beta per ignored notification
    floor: float = -0.03  # declared-interest floor against weak negatives


@dataclass(frozen=True)
class Evidence:
    alpha: float = 0.0
    beta: float = 0.0  # strong negatives (already x2)
    weak: float = 0.0  # weak-negative count

    def effective_beta(self, cfg: BetaConfig) -> float:
        return self.beta + cfg.weak_weight * self.weak


def population_mean(total: Evidence, cfg: BetaConfig) -> float:
    b = total.effective_beta(cfg)
    return (total.alpha + cfg.population_strength * cfg.base_rate) / (
        total.alpha + b + cfg.population_strength
    )


def posterior_mean(own: Evidence, population: float, cfg: BetaConfig) -> float:
    k = cfg.prior_strength
    return (own.alpha + k * population) / (own.alpha + own.effective_beta(cfg) + k)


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
    weak: float = 0.0
    declared: bool = False
    floor_applied: bool = False
    strong_value: float = 0.0  # value from strong evidence only (what the floor allows)

    def beta_params(self, cfg: BetaConfig) -> tuple[float, float]:
        """Parameters of the agent's posterior Beta for this key."""
        k, m = cfg.prior_strength, self.population
        return self.alpha + k * m, self.beta + cfg.weak_weight * self.weak + k * (1 - m)

    def floored(self, value: float, cfg: BetaConfig) -> float:
        return max(value, min(self.strong_value, cfg.floor)) if self.declared else value


@dataclass(frozen=True)
class Estimate:
    """A learned feature and everything it was computed from (stored in the routing trace)."""

    value: float  # centered, in [-1, 1]
    parts: list[KeyEstimate] = field(default_factory=list)
    prior_strength: float = 5.0

    @property
    def floor_applied(self) -> bool:
        return any(p.floor_applied for p in self.parts)


def estimate_key(key: str, own: Evidence, total: Evidence, cfg: BetaConfig,
                 weight: float = 1.0, declared: bool = False) -> KeyEstimate:  # fmt: skip
    m = population_mean(total, cfg)
    value = centered(posterior_mean(own, m, cfg), m)
    strong = centered(posterior_mean(Evidence(own.alpha, own.beta), m, cfg), m)
    part = KeyEstimate(key, own.alpha, own.beta, round(m, 4),
                       round(posterior_mean(own, m, cfg), 4), value, weight, own.weak,
                       declared, strong_value=strong)  # fmt: skip
    floored = part.floored(value, cfg)
    if floored == value:
        return part
    return KeyEstimate(part.key, part.alpha, part.beta, part.population, part.posterior,
                       floored, weight, own.weak, declared, True, strong)  # fmt: skip


def combine(parts: Sequence[KeyEstimate], cfg: BetaConfig) -> Estimate | None:
    """Weighted mean of the per-key values; None when there is nothing to combine."""
    total = sum(p.weight for p in parts)
    if not parts or total <= 0:
        return None
    value = sum(p.value * p.weight for p in parts) / total
    return Estimate(round(value, 4), list(parts), cfg.prior_strength)


def sample_value(est: Estimate, rng: random.Random, cfg: BetaConfig) -> float:
    """One Thompson draw of the feature: p ~ Beta(posterior) per key, centered, floored,
    combined with the same weights as the mean."""
    total = sum(p.weight for p in est.parts)
    if total <= 0:
        return est.value
    acc = 0.0
    for p in est.parts:
        a, b = p.beta_params(cfg)
        draw = rng.betavariate(max(a, 1e-6), max(b, 1e-6))
        acc += p.floored(centered(draw, p.population), cfg) * p.weight
    return acc / total


def category_prior(
    agent_id: str,
    categories: Sequence[tuple[str, float]],
    own: Mapping[tuple[str, str], Evidence],
    totals: Mapping[str, Evidence],
    cfg: BetaConfig,
    declared: frozenset[str] = frozenset(),
) -> Estimate | None:
    """Relevance prior of `agent_id` for a post with these (category, confidence) pairs."""
    parts = [
        estimate_key(
            c,
            own.get((agent_id, c), Evidence()),
            totals.get(c, Evidence()),
            cfg,
            w,
            declared=c in declared,
        )
        for c, w in categories
    ]
    return combine(parts, cfg)
