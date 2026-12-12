"""Edge learning: how often notifications triggered by a graph edge are accepted.

acceptance  = strong positives / (strong positives + strong negatives), across all agents
smoothed    = (pos + k * pooled) / (pos + neg + k)       pooled = acceptance of all edges
multiplier  = clamp(1 + gain * (smoothed - pooled), 0.5, 1.5)   only once pos + neg >= 20
effective   = configured weight * multiplier

An edge that works better than edges in general gains weight (up to 1.5x); one that mostly
annoys loses it (down to 0.5x, never removed: the judge and the agents' own priors still get a
say). Below the evidence minimum the multiplier is exactly 1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from app.feedback.priors import Evidence

ALL_EDGES = "*"


@dataclass(frozen=True)
class EdgeConfig:
    min_outcomes: int = 20
    smoothing: float = 10.0  # k
    gain: float = 2.0
    low: float = 0.5
    high: float = 1.5
    base_acceptance: float = 0.5  # pooled acceptance before any data


def edge_key(from_category: str, to_category: str, relation: str) -> str:
    return f"{from_category}->{to_category}:{relation}"


@dataclass(frozen=True)
class EdgeLearning:
    key: str
    positive: float
    negative: float
    acceptance: float | None  # raw, None without strong outcomes
    smoothed: float
    pooled: float
    multiplier: float


def pooled_acceptance(stats: Mapping[str, Evidence], cfg: EdgeConfig) -> float:
    total = stats.get(ALL_EDGES, Evidence())
    k = cfg.smoothing
    return (total.alpha + k * cfg.base_acceptance) / (total.alpha + total.beta + k)


def learn_edge(key: str, stats: Mapping[str, Evidence], cfg: EdgeConfig) -> EdgeLearning:
    own = stats.get(key, Evidence())
    pooled = pooled_acceptance(stats, cfg)
    resolved = own.alpha + own.beta
    smoothed = (own.alpha + cfg.smoothing * pooled) / (resolved + cfg.smoothing)
    multiplier = 1.0
    if resolved >= cfg.min_outcomes:
        multiplier = max(cfg.low, min(cfg.high, 1.0 + cfg.gain * (smoothed - pooled)))
    return EdgeLearning(
        key=key,
        positive=own.alpha,
        negative=own.beta,
        acceptance=round(own.alpha / resolved, 4) if resolved else None,
        smoothed=round(smoothed, 4),
        pooled=round(pooled, 4),
        multiplier=round(multiplier, 4),
    )


def multipliers(stats: Mapping[str, Evidence], cfg: EdgeConfig) -> dict[str, float]:
    """edge key -> multiplier, for every edge with stats (others are 1.0)."""
    return {k: learn_edge(k, stats, cfg).multiplier for k in stats if k != ALL_EDGES}
