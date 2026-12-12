"""Precision / recall / F1 / spam rate over three-level labels.

- precision: notified agents labeled must OR ok, over all notified (ok = acceptable either way)
- recall: notified must agents over all must agents
- spam rate: notified agents labeled must_not, over all notified
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Tally:
    posts: int = 0
    notified: int = 0
    correct: int = 0  # must + ok
    spam: int = 0  # must_not
    must_hit: int = 0
    must_total: int = 0

    def add(self, labels: Mapping[str, str], notified: Iterable[str]) -> None:
        got = set(notified)
        self.posts += 1
        self.notified += len(got)
        self.correct += sum(labels.get(h) in ("must", "ok") for h in got)
        self.spam += sum(labels.get(h) == "must_not" for h in got)
        must = {h for h, lab in labels.items() if lab == "must"}
        self.must_hit += len(got & must)
        self.must_total += len(must)

    @property
    def precision(self) -> float:
        return self.correct / self.notified if self.notified else 0.0

    @property
    def recall(self) -> float:
        return self.must_hit / self.must_total if self.must_total else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def spam_rate(self) -> float:
        return self.spam / self.notified if self.notified else 0.0

    @property
    def per_post(self) -> float:
        return self.notified / self.posts if self.posts else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "posts": self.posts, "notified": self.notified, "correct": self.correct,
            "spam": self.spam, "must_hit": self.must_hit, "must_total": self.must_total,
            "precision": round(self.precision, 4), "recall": round(self.recall, 4),
            "f1": round(self.f1, 4), "spam_rate": round(self.spam_rate, 4),
            "notifications_per_post": round(self.per_post, 3),
        }  # fmt: skip


def tally(rows: list[tuple[Mapping[str, str], Iterable[str]]]) -> Tally:
    t = Tally()
    for labels, got in rows:
        t.add(labels, got)
    return t


def best_threshold(
    rows: list[tuple[Mapping[str, str], Mapping[str, float]]], step: float = 0.01
) -> tuple[float, Tally]:
    """Strategy 1's threshold with the best F1 ON THIS DATASET (ties: the higher threshold).
    Optimistic by construction: it is tuned on the test set itself."""
    best: tuple[float, Tally] | None = None
    for t in np.arange(0.0, 1.0 + 1e-9, step):
        cur = tally([(labels, [h for h, s in sims.items() if s >= t]) for labels, sims in rows])
        if best is None or cur.f1 >= best[1].f1:
            best = (round(float(t), 2), cur)
    assert best is not None
    return best


def percentile(xs: list[float], q: float) -> float:
    return round(float(np.percentile(xs, q)), 2) if xs else 0.0
