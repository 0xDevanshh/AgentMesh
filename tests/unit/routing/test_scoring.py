from __future__ import annotations

import pytest

from app.routing.features import Features
from app.routing.scoring import Weights, score
from tests.helpers import make_settings


def feats(**kw: float) -> Features:
    base = {
        "semantic": 0.0, "cosine": None, "best_interest_id": None, "best_interest": None,
        "tags": 0.0, "tag_match": None, "prior": 0.0, "prior_raw": None, "affinity": 0.0,
        "affinity_raw": None, "fatigue": 0.0, "recent_notifications": 0, "daily_budget": 30,
        "mention": 0.0,
    }  # fmt: skip
    base.update(kw)
    return Features(**base)  # type: ignore[arg-type]


def test_defaults_match_the_documented_formula() -> None:
    w = Weights.from_settings(make_settings())
    assert (w.semantic, w.tags, w.prior, w.affinity, w.fatigue) == (0.40, 0.35, 0.15, 0.10, 0.15)
    assert w.positive_sum == pytest.approx(1.0)


def test_score_and_breakdown() -> None:
    s = score(feats(semantic=0.5, tags=0.6, prior=0.2, affinity=-0.1, fatigue=0.5), Weights())
    assert s.contributions == {
        "semantic": 0.2, "tags": 0.21, "prior": 0.03, "affinity": -0.01, "fatigue": -0.075,
    }  # fmt: skip
    assert s.total == pytest.approx(0.355)


def test_cold_start_learned_contributions_are_zero() -> None:
    s = score(feats(semantic=1.0, tags=1.0), Weights())
    assert s.contributions["prior"] == 0.0 and s.contributions["affinity"] == 0.0
    assert s.total == pytest.approx(0.75)  # max possible without learned signals
