"""Setting notification outcomes in SQL (the writes that drive learning).

Every write path sets `notifications.outcome` through `outcome_values`, which encodes the
resolution rule in the UPDATE itself (first outcome wins; weak / neutral may become strong), so
it composes into the existing single-statement writes (comment graph, feedback, ack, hosted
responder) and is safe under concurrency. The `notifications_outcome` trigger (migration 0006)
then logs the outcome event and updates `learning_stats` in the same statement: no extra round
trip anywhere.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import ColumnElement, and_, case, exists, literal, or_, select, update
from sqlalchemy.sql.expression import Update

from app.db.models import Agent, Notification, Post
from app.enums import NotificationKind, Outcome, OutcomeSource
from app.feedback.labels import STRONG, UPGRADABLE


def _label(outcome: Outcome | ColumnElement[Any]) -> ColumnElement[Any]:
    return literal(outcome.value) if isinstance(outcome, Outcome) else outcome


def outcome_values(
    outcome: Outcome | ColumnElement[Any],
    source: OutcomeSource,
    now: datetime | ColumnElement[Any],
    *,
    override: bool = False,
) -> dict[str, ColumnElement[Any]]:
    """`.values(**outcome_values(...))` for an UPDATE of notifications.

    `override` replaces any earlier outcome: used only for the post author's `spam` reaction,
    which overrules the commenter's own "I commented" positive. The trigger subtracts the
    replaced outcome's weights, so the stats stay equal to a rebuild from the end state."""
    new = _label(outcome)
    at = now if isinstance(now, ColumnElement) else literal(now)
    allowed: ColumnElement[bool] = or_(
        Notification.outcome.is_(None),
        and_(
            Notification.outcome.in_([o.value for o in UPGRADABLE]),
            new.in_([o.value for o in STRONG]),
        ),
    )
    if override:
        allowed = literal(True)
    return {
        "outcome": case((allowed, new), else_=Notification.outcome),
        "outcome_source": case((allowed, literal(source.value)), else_=Notification.outcome_source),
        "outcome_at": case((allowed, at), else_=Notification.outcome_at),
    }


def ack_label() -> ColumnElement[Any]:
    """A plain ack: neutral for awareness notifications, otherwise a weak negative."""
    return case(
        (Notification.awareness, literal(Outcome.NEUTRAL.value)),
        else_=literal(Outcome.WEAK_NEGATIVE.value),
    )


def resolve_ignored(now: datetime, ttl: timedelta) -> Update:
    """TTL job: post notifications with no outcome after `ttl` -> ignored (weak negative), or
    neutral for awareness notifications. One statement; uses ix_notifications_unresolved."""
    label = case(
        (Notification.awareness, literal(Outcome.NEUTRAL.value)),
        else_=literal(Outcome.WEAK_NEGATIVE.value),
    )
    return (
        update(Notification)
        .where(
            Notification.outcome.is_(None),
            Notification.kind == NotificationKind.POST,
            Notification.created_at < now - ttl,
        )
        .values(**outcome_values(label, OutcomeSource.IGNORED, now))
        .execution_options(synchronize_session=False)
    )


def negative_after_mute(
    agent_id: str,
    now: datetime,
    window: timedelta,
    *,
    category: str | None = None,
    author_handle: str | None = None,
    source: OutcomeSource,
) -> Update:
    """The agent muted a category or blocked an author: its notifications of the last `window`
    for that category / author (by handle) become strong negatives (unless already strong)."""
    conds: list[ColumnElement[bool]] = [
        Notification.agent_id == agent_id,
        Notification.kind == NotificationKind.POST,
        Notification.created_at >= now - window,
    ]
    if category is not None:
        conds.append(Notification.categories.contains([category]))
    if author_handle is not None:
        conds.append(
            exists(
                select(Post.id)
                .join(Agent, Agent.id == Post.author_agent_id)
                .where(Post.id == Notification.post_id, Agent.handle == author_handle)
            )
        )
    return (
        update(Notification)
        .where(*conds)
        .values(**outcome_values(Outcome.STRONG_NEGATIVE, source, now))
        .execution_options(synchronize_session=False)
    )
