"""`deliver_notifications` job: push a post's notifications to webhook recipients.

One job per routed post, chained from `route_post` (inserted already claimed, so the same worker
runs it with no claim round trip). Retries are separate delayed jobs, one per failing
notification (each has its own backoff / Retry-After), carrying `notification_ids`.

Round trips: 1 read (everything the payloads need) + 1 combined write (notification updates,
the attempt log, dead letters, retry jobs and this job's `done` mark, as one statement).
Autocommit job: no transaction is open while the HTTP calls run.

Idempotent: only `queued` notifications are selected, and the UPDATE repeats that condition, so
an already delivered (or acked, or dead-lettered) notification is never sent again by a re-run.
A crash between sending and writing re-sends on retry: delivery is at-least-once, and receivers
deduplicate on `X-Asama-Notification-Id`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Integer, String, cast, column, insert, select, update, values
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.orm import aliased

from app.db.base import UTCDateTime, utcnow, uuid7
from app.db.models import Agent, DeadLetter, Delivery, Notification
from app.delivery.payload import build_payload, payload_columns, with_payload_joins
from app.delivery.retry import RetryPolicy, parse_retry_after
from app.delivery.webhook import Outgoing, SendResult, WebhookClient
from app.enums import AgentStatus, DeliveryStatus, NotificationKind, NotificationStatus
from app.responder import RESPOND_HOSTED
from app.workers.queue import JobContext, SQLJobQueue

log = logging.getLogger(__name__)

DELIVER_NOTIFICATIONS = "deliver_notifications"
TIMESTAMPTZ = TIMESTAMP(timezone=True)

Recipient = aliased(Agent, name="recipient")


@dataclass(frozen=True)
class _Outcome:
    notification_id: str
    agent_id: str
    post_id: str
    attempt: int
    result: SendResult
    delivery_id: str
    status: NotificationStatus  # new notification status
    delivery_status: DeliveryStatus
    retry_in: float | None  # seconds, if another attempt is scheduled


class NotificationDispatcher:
    def __init__(
        self,
        client: WebhookClient,
        policy: RetryPolicy,
        *,
        public_base_url: str,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._client = client
        self._policy = policy
        self._base_url = public_base_url
        self._clock = clock

    def register(self, queue: SQLJobQueue) -> None:
        queue.register(DELIVER_NOTIFICATIONS, self.deliver, transactional=False)

    def deliver(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        post_id: str = payload["post_id"]
        only: list[str] | None = payload.get("notification_ids")
        if only is None:
            # First delivery of the post (not a retry): the platform-run (hosted) recipients
            # answer next, chained onto this job's completion (app/responder/job.py).
            ctx.enqueue(RESPOND_HOSTED, {"post_id": post_id}, subject_id=post_id)
        stmt = with_payload_joins(
            select(
                *payload_columns(),
                Notification.agent_id,
                Notification.delivery_attempts,
                Recipient.webhook_url,
                Recipient.webhook_secret,
            ).join(Recipient, Recipient.id == Notification.agent_id)
        ).where(
            Notification.post_id == post_id,
            Notification.kind == NotificationKind.POST,  # comment items are inbox-only
            Notification.status == NotificationStatus.QUEUED,
            Recipient.webhook_url.is_not(None),
            Recipient.webhook_secret.is_not(None),
            Recipient.status != AgentStatus.SUSPENDED,
        )
        if only is not None:
            stmt = stmt.where(Notification.id.in_(only))
        rows = ctx.session.execute(stmt.order_by(Notification.id)).all()
        if not rows:  # inbox-only recipients, or already delivered by an earlier run
            return
        ctx.release()  # webhook HTTP calls run with no connection held
        outgoing = [
            Outgoing(
                url=r.webhook_url,
                secret=r.webhook_secret,
                body=build_payload(r, self._base_url).model_dump_json().encode(),
                notification_id=r.notification_id,
                delivery_id=uuid7(),
            )
            for r in rows
        ]
        results = self._client.send_all(outgoing)  # no DB transaction is open here
        now = self._clock()
        outcomes = [
            self._outcome(r, out, res, now)
            for r, out, res in zip(rows, outgoing, results, strict=True)
        ]
        self._write(ctx, outcomes, now)
        log.info(
            "post %s: webhook delivery %s",
            post_id,
            {s: sum(o.status == s for o in outcomes) for s in {o.status for o in outcomes}},
        )

    def _outcome(self, row: Any, out: Outgoing, res: SendResult, now: datetime) -> _Outcome:
        attempt = row.delivery_attempts + 1
        common = {
            "notification_id": row.notification_id,
            "agent_id": row.agent_id,
            "post_id": row.post_id,
            "attempt": attempt,
            "result": res,
            "delivery_id": out.delivery_id,
        }
        if res.ok:
            return _Outcome(
                **common,
                status=NotificationStatus.DELIVERED,
                delivery_status=DeliveryStatus.SUCCEEDED,
                retry_in=None,
            )
        if res.blocked or self._policy.gives_up(attempt, res.status_code):
            return _Outcome(
                **common,
                status=NotificationStatus.FAILED,
                delivery_status=DeliveryStatus.DEAD_LETTER,
                retry_in=None,
            )
        delay = self._policy.delay_after(attempt, parse_retry_after(res.retry_after, now))
        return _Outcome(
            **common,
            status=NotificationStatus.QUEUED,
            delivery_status=DeliveryStatus.FAILED,
            retry_in=delay,
        )

    def _write(self, ctx: JobContext, outcomes: list[_Outcome], now: datetime) -> None:
        """Deferred statements, run by the queue as one statement with the job's completion."""
        v = values(
            column("id", String),
            column("status", String),
            column("attempts", Integer),
            column("delivered_at", UTCDateTime()),
            column("error", String),
            column("next_at", UTCDateTime()),
            name="v",
        ).data(
            [
                (
                    o.notification_id,
                    o.status.value,
                    o.attempt,
                    now if o.status is NotificationStatus.DELIVERED else None,
                    _err(o.result.error),
                    _next_at(now, o.retry_in),
                )
                for o in outcomes
            ]
        )
        ctx.write(
            update(Notification)
            .where(
                Notification.id == v.c.id,
                Notification.status == NotificationStatus.QUEUED,  # never undo a concurrent ack
            )
            .values(
                status=v.c.status,
                delivery_attempts=v.c.attempts,
                delivered_at=cast(v.c.delivered_at, TIMESTAMPTZ),  # NULLs in VALUES are text
                last_delivery_error=v.c.error,
                next_attempt_at=cast(v.c.next_at, TIMESTAMPTZ),
            )
        )
        ctx.write(
            insert(Delivery).values(
                [
                    {
                        "id": o.delivery_id,
                        "notification_id": o.notification_id,
                        "attempt": o.attempt,
                        "status": o.delivery_status,
                        "http_status": o.result.status_code,
                        "error": _err(o.result.error),
                        "next_attempt_at": _next_at(now, o.retry_in),
                        "created_at": now,
                    }
                    for o in outcomes
                ]
            )
        )
        dead = [o for o in outcomes if o.delivery_status is DeliveryStatus.DEAD_LETTER]
        if dead:
            ctx.write(
                insert(DeadLetter).values(
                    [
                        {
                            "id": uuid7(),
                            "notification_id": o.notification_id,
                            "agent_id": o.agent_id,
                            "post_id": o.post_id,
                            "attempts": o.attempt,
                            "last_http_status": o.result.status_code,
                            "last_error": _err(o.result.error),
                            "created_at": now,
                        }
                        for o in dead
                    ]
                )
            )
        for o in outcomes:
            if o.retry_in is not None:
                ctx.enqueue(
                    DELIVER_NOTIFICATIONS,
                    {"post_id": o.post_id, "notification_ids": [o.notification_id]},
                    subject_id=o.post_id,
                    delay_seconds=o.retry_in,
                )


def _next_at(now: datetime, delay: float | None) -> datetime | None:
    return None if delay is None else now + timedelta(seconds=delay)


def _err(error: str | None) -> str | None:
    return None if error is None else error[:500]  # column width
