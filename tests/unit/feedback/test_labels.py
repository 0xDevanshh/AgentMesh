"""Outcome taxonomy: resolution rule, awareness, weights (and the SQL copy of the weights)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from app.enums import Intent, Outcome
from app.feedback.labels import (
    AFFINITY_WEIGHTS,
    EDGE_WEIGHTS,
    PRIOR_WEIGHTS,
    WEAK_COUNT,
    Weights,
    ack_outcome,
    can_resolve,
    delta,
    ignored_outcome,
    is_awareness,
)

MIGRATION = (
    Path(__file__).resolve().parents[3] / "migrations" / "versions" / "0007_relevance_weights.py"
)


def _sql_weights() -> dict[tuple[str, str], float]:
    spec = importlib.util.spec_from_file_location("m0007", MIGRATION)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pairs = re.findall(
        r"WHEN kind = '(\w+)'\s+AND label = '(\w+)'\s+THEN ([\d.]+)", mod.WEIGHT_FUNCTION
    )
    return {(k, label): float(w) for k, label, w in pairs}


def test_sql_learn_w_matches_the_python_weights() -> None:
    sql = _sql_weights()
    tables = {"prior": PRIOR_WEIGHTS, "strong": AFFINITY_WEIGHTS, "edge": EDGE_WEIGHTS}
    for name, table in tables.items():
        for outcome in Outcome:
            w = table.get(outcome, Weights())
            assert sql.get((f"{name}_a", outcome.value), 0.0) == w.alpha, (name, outcome)
            assert sql.get((f"{name}_b", outcome.value), 0.0) == w.beta, (name, outcome)
    for outcome in Outcome:
        assert sql.get(("prior_w", outcome.value), 0.0) == WEAK_COUNT.get(outcome, 0.0), outcome


def test_prior_weights_are_the_documented_ones() -> None:
    assert PRIOR_WEIGHTS[Outcome.STRONG_POSITIVE] == Weights(alpha=1.0)
    assert PRIOR_WEIGHTS[Outcome.STRONG_NEGATIVE] == Weights(beta=2.0)
    assert PRIOR_WEIGHTS[Outcome.WEAK_NEGATIVE] == Weights()  # counted, weighted in Python
    assert WEAK_COUNT == {Outcome.WEAK_NEGATIVE: 1.0}
    assert PRIOR_WEIGHTS[Outcome.NEUTRAL] == Weights()


def test_affinity_and_edges_learn_only_from_strong_outcomes() -> None:
    for table in (AFFINITY_WEIGHTS, EDGE_WEIGHTS):
        assert Outcome.WEAK_NEGATIVE not in table and Outcome.NEUTRAL not in table


def test_upgrading_weak_to_strong_adds_only_the_strong_weight() -> None:
    d = delta(PRIOR_WEIGHTS, Outcome.STRONG_NEGATIVE, Outcome.WEAK_NEGATIVE)
    assert d.alpha == 0.0 and d.beta == pytest.approx(2.0)  # the weak count is removed in `wn`


@pytest.mark.parametrize(
    ("current", "new", "ok"),
    [
        (None, Outcome.WEAK_NEGATIVE, True),
        (Outcome.WEAK_NEGATIVE, Outcome.STRONG_POSITIVE, True),
        (Outcome.NEUTRAL, Outcome.STRONG_NEGATIVE, True),
        (Outcome.WEAK_NEGATIVE, Outcome.NEUTRAL, False),
        (Outcome.STRONG_POSITIVE, Outcome.STRONG_NEGATIVE, False),
        (Outcome.STRONG_NEGATIVE, Outcome.WEAK_NEGATIVE, False),
    ],
)
def test_first_outcome_wins_except_upgrades_to_strong(
    current: Outcome | None, new: Outcome, ok: bool
) -> None:
    assert can_resolve(current.value if current else None, new) is ok


def test_bajaj_acking_olas_petrol_update_is_neutral_not_negative() -> None:
    # Ola Electric's petrol-price post is a market update, and Ola is Bajaj's competitor.
    aware = is_awareness(Intent.MARKET_UPDATE.value, author_is_competitor=True)
    assert aware and ack_outcome() is Outcome.NEUTRAL and ignored_outcome(aware) is Outcome.NEUTRAL
    assert is_awareness(Intent.REGULATORY_UPDATE.value, author_is_competitor=False)
    assert is_awareness(Intent.OFFER_DISCOUNT.value, author_is_competitor=True)


def test_ack_without_comment_is_neutral_even_for_an_offer() -> None:
    # We learn relevance, not engagement: looking and passing is not evidence of irrelevance.
    aware = is_awareness(Intent.OFFER_DISCOUNT.value, author_is_competitor=False)
    assert not aware and ack_outcome() is Outcome.NEUTRAL


def test_ignoring_an_offer_is_a_weak_negative() -> None:
    assert ignored_outcome(awareness=False) is Outcome.WEAK_NEGATIVE
