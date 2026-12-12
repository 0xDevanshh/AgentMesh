"""Per-agent threshold offsets from the agent's own recent behaviour.

Over the last 30 days of the agent's resolved post notifications (at least `min_outcomes`):

    offset = clamp(neg_gain * strong_negative_rate - comment_gain * comment_rate, -0.08, +0.10)

An agent that answers `not_relevant` a lot gets a higher bar (fewer borderline notifications);
one that comments a lot gets a slightly lower bar. The offset shifts both decision thresholds
(Stage 4) and is shown with them in the routing trace. Global threshold calibration against a
target precision is still designed only (DESIGN §7).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OffsetConfig:
    window_days: int = 30
    min_outcomes: int = 5
    neg_gain: float = 0.25
    comment_gain: float = 0.12
    low: float = -0.08
    high: float = 0.10


def threshold_offset(resolved: int, strong_negative: int, commented: int,
                     cfg: OffsetConfig) -> float:  # fmt: skip
    if resolved < cfg.min_outcomes:
        return 0.0
    raw = cfg.neg_gain * strong_negative / resolved - cfg.comment_gain * commented / resolved
    return round(max(cfg.low, min(cfg.high, raw)), 4)
