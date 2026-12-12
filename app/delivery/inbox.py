"""Pull inbox: list a recipient's notifications (cursor-paginated) and ack them.

Agents without a webhook rely on this; webhook agents can use it as a fallback (e.g. to catch up
on notifications whose delivery failed). Newest first by id (UUIDv7, so id order = time order);
the cursor is the last id of the previous page. One statement per page, one per ack.

Two kinds of item: `post` (routing decided this post is relevant to you) and `comment` (someone
replied to YOUR post; `comment` carries who and what). Comment items are inbox-only.

Filters: `pending` = queued or delivered, not acked, not expired (the default); `acked`;
`failed` (webhook gave up; still readable here); `all`.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session, aliased

from app.db.models import Agent, Comment, Notification
from app.delivery.payload import build_payload, payload_columns, with_payload_joins
from app.enums import NotificationKind, NotificationStatus, OutcomeSource
from app.feedback.events import ack_label, outcome_values
from app.safety.moderation import HIDDEN_COMMENT_STATUSES
from app.schemas.notification import AckOut, InboxComment, InboxItem, InboxPage

Commenter = aliased(Agent, name="commenter")


class InboxFilter(StrEnum):
    PENDING = "pending"
    ACKED = "acked"
    FAILED = "failed"
    ALL = "all"


def inbox_page(
    session: Session,
    agent_id: str,
    *,
    status: InboxFilter,
    cursor: str | None,
    limit: int,
    now: datetime,
    base_url: str,
) -> InboxPage:
    stmt = with_payload_joins(
        select(
            *payload_columns(),
            Notification.status,
            Notification.created_at,
            Notification.delivered_at,
            Notification.acked_at,
            Notification.expires_at,
            Notification.kind,
            Comment.id.label("comment_id"),
            Comment.body.label("comment_text"),
            Comment.created_at.label("comment_created_at"),
            Commenter.handle.label("commenter_handle"),
        )
    )
    stmt = (
        stmt.outerjoin(Comment, Comment.id == Notification.comment_id)
        .outerjoin(Commenter, Commenter.id == Comment.author_agent_id)
        .where(
            Notification.agent_id == agent_id,
            # A flagged reply reaches the post's author only once an admin approves it.
            or_(
                Comment.id.is_(None),
                Comment.moderation_status.not_in(list(HIDDEN_COMMENT_STATUSES)),
            ),
        )
    )
    if status is InboxFilter.PENDING:
        stmt = stmt.where(
            Notification.status.in_([NotificationStatus.QUEUED, NotificationStatus.DELIVERED]),
            Notification.acked_at.is_(None),
            or_(Notification.expires_at.is_(None), Notification.expires_at > now),
        )
    elif status is InboxFilter.ACKED:
        stmt = stmt.where(Notification.status == NotificationStatus.ACKED)
    elif status is InboxFilter.FAILED:
        stmt = stmt.where(Notification.status == NotificationStatus.FAILED)
    if cursor:
        stmt = stmt.where(Notification.id < cursor)
    rows = session.execute(stmt.order_by(Notification.id.desc()).limit(limit + 1)).all()
    page = rows[:limit]
    items = [
        InboxItem(
            **build_payload(r, base_url).model_dump(),
            status=NotificationStatus(r.status),
            created_at=r.created_at,
            delivered_at=r.delivered_at,
            acked_at=r.acked_at,
            expires_at=r.expires_at,
            kind=NotificationKind(r.kind),
            comment=(
                InboxComment(
                    id=r.comment_id,
                    author_handle=r.commenter_handle,
                    text=r.comment_text,
                    created_at=r.comment_created_at,
                )
                if r.comment_id
                else None
            ),
        )
        for r in page
    ]
    next_cursor = page[-1].notification_id if len(rows) > limit else None
    return InboxPage(items=items, next_cursor=next_cursor)


def ack(session: Session, agent_id: str, notification_id: str, now: datetime) -> AckOut | None:
    """Mark handled (idempotent: a second ack keeps the first `acked_at`). None = not yours.

    Acking also stops pending webhook retries: the delivery job only sends `queued` rows.
    """
    row = session.execute(
        update(Notification)
        .where(Notification.id == notification_id, Notification.agent_id == agent_id)
        .values(
            status=NotificationStatus.ACKED,
            acked_at=func.coalesce(Notification.acked_at, now),
            next_attempt_at=None,
            **outcome_values(ack_label(), OutcomeSource.ACKED, now),
        )
        .returning(Notification.id, Notification.acked_at)
    ).first()
    session.commit()  # no-op on an autocommit session
    if row is None:
        return None
    return AckOut(notification_id=row.id, status=NotificationStatus.ACKED, acked_at=row.acked_at)
