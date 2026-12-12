"""Learned signals for one routed post, built from `learning_stats` rows loaded in the same
batched statement as the fatigue counts (app/routing/pipeline.py), so learning adds no query.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.config import Settings
from app.feedback.affinity import author_affinity
from app.feedback.priors import BetaConfig, Estimate, Evidence, category_prior

ALL_AUTHORS = "*"


def beta_config(settings: Settings) -> BetaConfig:
    return BetaConfig(
        prior_strength=settings.learn_prior_strength,
        base_rate=settings.learn_base_rate,
        weak_weight=settings.learn_weak_negative_weight,
        floor=settings.learn_declared_floor,
    )


@dataclass
class StatsSignals:
    """Implements app.routing.features.LearnedSignals over preloaded evidence."""

    cfg: BetaConfig = field(default_factory=BetaConfig)
    category: dict[tuple[str, str], Evidence] = field(default_factory=dict)  # (agent, cat)
    category_totals: dict[str, Evidence] = field(default_factory=dict)  # cat -> pooled
    author: dict[tuple[str, str], Evidence] = field(default_factory=dict)  # (agent, author)
    author_total: Evidence = field(default_factory=Evidence)

    def add(self, kind: str, subject: str, key: str, alpha: float, beta: float,
            weak: float = 0.0) -> None:  # fmt: skip
        ev = Evidence(alpha, beta, weak)
        if kind == "category":
            if subject:
                self.category[(subject, key)] = ev
            else:
                self.category_totals[key] = ev
        elif kind == "author":
            if subject:
                self.author[(subject, key)] = ev
            elif key == ALL_AUTHORS:
                self.author_total = ev

    def prior(
        self,
        agent_id: str,
        categories: Sequence[tuple[str, float]],
        declared: frozenset[str] = frozenset(),
    ) -> Estimate | None:
        return category_prior(
            agent_id, categories, self.category, self.category_totals, self.cfg, declared
        )

    def affinity(self, agent_id: str, author_id: str) -> Estimate | None:
        return author_affinity(agent_id, author_id, self.author, self.author_total, self.cfg)
