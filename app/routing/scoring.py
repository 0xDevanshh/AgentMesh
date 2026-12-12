"""Stage 3b — linear score with a full per-feature breakdown.

score = w_semantic*semantic + w_tags*tags + w_prior*prior + w_affinity*affinity
        - w_fatigue*fatigue
Defaults 0.40 / 0.35 / 0.15 / 0.10 / 0.15: positive weights sum to 1.0, so a candidate that is a
perfect semantic + tag match with neutral learned signals and no fatigue scores 0.75, and learned
signals can move it by at most ±0.25. A mention bypasses the score (decision stage).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.routing.features import Features


@dataclass(frozen=True)
class Weights:
    semantic: float = 0.40
    tags: float = 0.35
    prior: float = 0.15
    affinity: float = 0.10
    fatigue: float = 0.15

    @classmethod
    def from_settings(cls, s: Settings) -> Weights:
        return cls(s.w_semantic, s.w_tags, s.w_prior, s.w_affinity, s.w_fatigue)

    @property
    def positive_sum(self) -> float:
        return self.semantic + self.tags + self.prior + self.affinity


@dataclass(frozen=True)
class Score:
    total: float
    contributions: dict[str, float]


def score(f: Features, w: Weights) -> Score:
    contributions = {
        "semantic": w.semantic * f.semantic,
        "tags": w.tags * f.tags,
        "prior": w.prior * f.prior,
        "affinity": w.affinity * f.affinity,
        "fatigue": -w.fatigue * f.fatigue,
    }
    return Score(
        total=round(sum(contributions.values()), 4),
        contributions={k: round(v, 4) for k, v in contributions.items()},
    )
