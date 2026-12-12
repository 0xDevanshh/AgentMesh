"""Dead-letter listing and replay (admin).

Replay = 1 read + 1 statement. The statement stamps the dead letter `replayed_at` (only if it
isn't replayed yet), resets its notification to `queued` with 0 attempts, and inserts a
`deliver_notifications` job for just that notification. The reset and the job both select FROM
the stamping step, so a concurrent second replay matches no row and queues nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import cast

from sqlalchemy import Table, select, update
from sqlalchemy.orm import Session

from app.db.graph_insert import dependent_cte
from app.db.models import DeadLetter, Job, Notification
from app.delivery.dispatcher import DELIVER_NOTIFICATIONS
from app.enums import NotificationStatus
from app.workers.queue import SQLJobQueue


class DeadLetterNotFound(LookupError):
    pass


class AlreadyReplayed(RuntimeError):
    pass


@dataclass(frozen=True)
class Replayed:
    dead_letter_id: str
    notification_id: str
    job_id: str


def list_dead_letters(session: Session, *, include_replayed: bool, limit: int) -> list[DeadLetter]:
    stmt = select(DeadLetter).order_by(DeadLetter.id.desc()).limit(limit)
    if not include_replayed:
        stmt = stmt.where(DeadLetter.replayed_at.is_(None))
    return list(session.scalars(stmt))


def replay(session: Session, queue: SQLJobQueue, dead_letter_id: str, now: datetime) -> Replayed:
    """Re-queue one dead-lettered notification. The caller calls `queue.notify()` afterwards."""
    dl = session.execute(
        select(DeadLetter.notification_id, DeadLetter.post_id, DeadLetter.replayed_at).where(
            DeadLetter.id == dead_letter_id
        )
    ).first()
    if dl is None:
        raise DeadLetterNotFound(dead_letter_id)
    if dl.replayed_at is not None:
        raise AlreadyReplayed(dead_letter_id)
    job = queue.new_job_row(
        DELIVER_NOTIFICATIONS,
        {"post_id": dl.post_id, "notification_ids": [dl.notification_id]},
        subject_id=dl.post_id,
    )
    marked = (
        update(DeadLetter)
        .where(DeadLetter.id == dead_letter_id, DeadLetter.replayed_at.is_(None))
        .values(replayed_at=now)
        .returning(DeadLetter.notification_id)
        .cte("marked")
    )
    reset = (
        update(Notification)
        .where(Notification.id.in_(select(marked.c.notification_id)))
        .values(
            status=NotificationStatus.QUEUED,
            delivery_attempts=0,
            last_delivery_error=None,
            next_attempt_at=None,
            delivered_at=None,
        )
        .cte("reset")
    )
    new_job = dependent_cte(cast(Table, Job.__table__), [job], marked, "new_job")
    row = session.execute(select(marked.c.notification_id).add_cte(reset, new_job)).first()
    session.commit()  # no-op on an autocommit session
    if row is None:  # replayed concurrently between the read and the statement
        raise AlreadyReplayed(dead_letter_id)
    return Replayed(dead_letter_id, dl.notification_id, str(job["id"]))
