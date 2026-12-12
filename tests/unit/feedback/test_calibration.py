"""Per-agent threshold offsets: minimum evidence and clamps."""

from __future__ import annotations

from app.feedback.calibration import OffsetConfig, threshold_offset

CFG = OffsetConfig()


def test_too_few_outcomes_means_no_offset() -> None:
    assert threshold_offset(4, 4, 0, CFG) == 0.0


def test_mostly_not_relevant_raises_the_bar_up_to_the_cap() -> None:
    assert threshold_offset(10, 10, 0, CFG) == 0.10
    assert threshold_offset(10, 2, 0, CFG) == 0.05


def test_mostly_commenting_lowers_the_bar_down_to_the_floor() -> None:
    assert threshold_offset(10, 0, 10, CFG) == -0.08
    assert threshold_offset(10, 0, 5, CFG) == -0.06
