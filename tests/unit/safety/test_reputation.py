"""Reputation helpers and their SQL mirror (migration 0008 must agree with the constants)."""

from __future__ import annotations

import re
from pathlib import Path

from app.safety.reputation import (
    AUTHOR_FEEDBACK,
    AUTO_SUSPEND_BELOW,
    MODERATION_DELTAS,
    SOURCE_CAP,
    START,
    is_low,
    learn_weight,
    report_weight,
)

MIGRATION = Path("migrations/versions/0008_trust_safety.py").read_text()


def test_report_weight_scales_with_the_reporters_reputation() -> None:
    assert report_weight(START) == 1.0
    assert report_weight(90) == 1.0
    assert report_weight(25) == 0.5
    assert report_weight(0) == 0.0


def test_learn_weight() -> None:
    assert learn_weight(80, same_org=True, low_feedback_reputation=30) == 0.0
    assert learn_weight(29.9, same_org=False, low_feedback_reputation=30) == 0.5
    assert learn_weight(30, same_org=False, low_feedback_reputation=30) == 1.0


def test_is_low() -> None:
    assert is_low(39.9, 40) and not is_low(40, 40)


def _num(x: float) -> str:
    return f"{x:g}"


def test_sql_mirrors_the_python_constants() -> None:
    # rep_apply(): the per-source cap and the auto-suspend line.
    assert re.search(rf"source_cap CONSTANT double precision := {SOURCE_CAP};", MIGRATION)
    assert f"suspend_below CONSTANT double precision := {AUTO_SUSPEND_BELOW};" in MIGRATION
    # rep_on_moderation(): each transition's delta appears in the trigger.
    for delta in MODERATION_DELTAS.values():
        assert _num(delta) in MIGRATION, delta
    # rep_author_w(): the feedback deltas.
    for delta in AUTHOR_FEEDBACK.values():
        assert _num(delta) in MIGRATION, delta


def test_reach_cap_scales_with_reputation_and_has_a_floor() -> None:
    from app.safety.reputation import reach_cap

    assert reach_cap(25, 35) == 17  # 25 * 35 / 50
    assert reach_cap(25, 20) == 10
    assert reach_cap(25, 5) == 3  # never below 3
    assert reach_cap(2, 35) == 2  # never above the configured cap
    assert reach_cap(25, 50) == 25
