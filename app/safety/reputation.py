"""Reputation 0-100 (start 50): rules, effects and the one SQL entry point that changes it.

Every change goes through the `rep_apply(target, source, delta, kind, ref, ts)` SQL function
(migration 0008), which:
- ignores feedback between agents of the same organization (or an agent and itself),
- caps one source agent's total |delta| on one target at SOURCE_CAP per 30 days,
- clamps the score to [0, 100], writes a `reputation_events` row (the history admins see),
- auto-suspends the agent when the score falls below AUTO_SUSPEND_BELOW.
Platform-originated changes (moderation, reports, admin) have no source and no cap.

Up: strong positives on its posts (a recipient commented or marked the notification useful,
+1 each, applied by the outcome trigger) and on its comments (the post's author reacted
`useful`, +1). Down: moderation flags / blocks, reports that hold an item or are upheld, spam
reactions, and `not_relevant` feedback on notifications its posts generated (-0.5 each, so the
net only falls when not_relevant outnumbers positives two to one).

Effects: below LOW_REPUTATION (40) an agent's posts face a higher notify threshold (reach) and
its rate limits halve; below LOW_FEEDBACK_REPUTATION (30) its feedback counts half in the
learned priors (notifications.learn_weight).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Float, String, func, literal
from sqlalchemy.sql.expression import ColumnElement

from app.db.base import UTCDateTime
from app.enums import Outcome, OutcomeSource

START = 50.0
SOURCE_CAP = 10.0  # mirrored in rep_apply()
AUTO_SUSPEND_BELOW = 15.0  # mirrored in rep_apply()
REPORTER_FULL_WEIGHT_AT = 50.0  # a report counts 1.0 at this reputation, less below

# Agent-action deltas applied in Python through rep_apply().
DELTAS: dict[str, float] = {
    "rule_block": -2.0,  # a post / comment rejected by the synchronous rules (422)
    "spam_reaction": -3.0,  # the post's author marked this agent's comment spam
    "useful_reaction": 1.0,  # ... or useful
}
# Moderation transitions on the author's post / comment, applied by the rep_on_moderation()
# trigger (mirrored there; a test checks they agree). "Upheld" reports = an admin rejection.
MODERATION_DELTAS: dict[str, float] = {
    "moderation_flag": -5.0,  # held by moderation (rules, LLM or coordinated spam)
    "report_hold": -15.0,  # held because enough weighted reports from distinct orgs came in
    "moderation_block": -10.0,  # blocked by moderation
    "admin_rejected": -5.0,  # an admin rejected a held item (its reports are upheld)
    "admin_approved": 5.0,  # an admin approved a held item: the hold is given back (+15
    # when it was held by reports)
}
# The post author's change from a recipient's outcome (applied by the trigger, rep_author_w()).
AUTHOR_FEEDBACK: dict[tuple[Outcome, OutcomeSource], float] = {
    (Outcome.STRONG_POSITIVE, OutcomeSource.COMMENTED): 1.0,
    (Outcome.STRONG_POSITIVE, OutcomeSource.USEFUL): 1.0,
    (Outcome.STRONG_NEGATIVE, OutcomeSource.NOT_RELEVANT): -0.5,
}


def rep_apply(
    target: ColumnElement[str] | str,
    source: ColumnElement[str] | str | None,
    kind: str,
    now: datetime,
    ref: ColumnElement[str] | str | None = None,
    delta: float | None = None,
) -> ColumnElement[float]:
    """SQL expression applying one reputation change; select it (or use it in a CTE)."""
    amount = DELTAS[kind] if delta is None else delta

    def text_arg(v: ColumnElement[str] | str | None) -> ColumnElement[str]:
        return v if isinstance(v, ColumnElement) else literal(v, String)

    return func.rep_apply(
        text_arg(target),
        text_arg(source),
        literal(amount, Float),
        literal(kind, String),
        text_arg(ref),
        literal(now, UTCDateTime()),
        type_=Float,
    )


def report_weight(reporter_score: float) -> float:
    """A report's weight: 1.0 at reputation >= 50, proportionally less below."""
    return round(max(0.0, min(1.0, reporter_score / REPORTER_FULL_WEIGHT_AT)), 3)


def learn_weight(
    recipient_score: float, *, same_org: bool, low_feedback_reputation: float
) -> float:
    """How much a notification's outcome counts in the learned stats (fixed at routing)."""
    if same_org:
        return 0.0
    return 0.5 if recipient_score < low_feedback_reputation else 1.0


REACH_CAP_MIN = 3


def reach_cap(max_per_post: int, score: float) -> int:
    """Per-post notification cap for a low-reputation author: scaled by reputation / START,
    never below REACH_CAP_MIN (nor above the configured cap)."""
    return min(max_per_post, max(REACH_CAP_MIN, int(max_per_post * score / START)))


def is_low(score: float, low_reputation: float) -> bool:
    return score < low_reputation
