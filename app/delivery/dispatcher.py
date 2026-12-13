"""`deliver_notifications` job: push a post's notifications to webhook recipients.

One job per routed post, chained from `route_post` (inserted already claimed, so the same worker
runs it with no claim round trip). Retries are separate delayed jobs, one per failing
notification (each has its own backoff / Retry-After), carrying `notification_ids`.

Round trips: 1 read (everything the payloads need) + 1 combined write (notification updates,
the attempt log, dead letters, retry jobs and this job's `done` mark, as one statement).
Autocommit job: no transaction is open while the HTTP calls run.

Circuit breaker (app/delivery/circuit_breaker.py): the endpoint's state comes with the read and
is written with the combined write. While a circuit is open, that endpoint's notifications stay
`queued` (inbox-visible) and get a delayed retry job that uses up no attempt.

Idempotent: only `queued` notifications are selected, and the UPDATE repeats that condition, so
an already delivered (or acked, or dead-lettered) notification is never sent again by a re-run.
A crash between sending and writing re-sends on retry: delivery is at-least-once, and receivers
deduplicate on `X-Asama-Notification-Id`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Integer, String, cast, column, insert, select, update, values
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import aliased

from app.db.base import UTCDateTime, utcnow, uuid7
from app.db.models import Agent, DeadLetter, Delivery, Notification, WebhookCircuit
from app.delivery.circuit_breaker import (
    Admission,
    BreakerConfig,
    Circuit,
    CircuitState,
    admit,
    deferred_delay,
    record,
)
from app.delivery.payload import build_payload, payload_columns, with_payload_joins
from app.delivery.retry import RetryPolicy, parse_retry_after
from app.delivery.webhook import Outgoing, SendResult, WebhookClient
from app.enums import (
    AgentStatus,
    DeliveryMode,
    DeliveryStatus,
    NotificationKind,
    NotificationStatus,
)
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


@dataclass(frozen=True)
class _Gate:
    circuit: Circuit | None
    admission: Admission
    send_ids: frozenset[str]
    deferred_ids: list[str]


class NotificationDispatcher:
    def __init__(
        self,
        client: WebhookClient,
        policy: RetryPolicy,
        *,
        public_base_url: str,
        clock: Callable[[], datetime] = utcnow,
        breaker: BreakerConfig | None = None,
    ) -> None:
        self._client = client
        self._policy = policy
        self._base_url = public_base_url
        self.clock = clock
        self._breaker = breaker or BreakerConfig()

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
                WebhookCircuit.state.label("circuit_state"),
                WebhookCircuit.consecutive_failures.label("circuit_failures"),
                WebhookCircuit.opened_at.label("circuit_opened_at"),
            )
            .join(Recipient, Recipient.id == Notification.agent_id)
            .outerjoin(WebhookCircuit, WebhookCircuit.endpoint == Recipient.webhook_url)
        ).where(
            Notification.post_id == post_id,
            Notification.kind == NotificationKind.POST,  # comment items are inbox-only
            Notification.status == NotificationStatus.QUEUED,
            Recipient.webhook_url.is_not(None),
            Recipient.delivery_mode == DeliveryMode.WEBHOOK,  # stored-but-disabled hooks: inbox
            Recipient.webhook_secret.is_not(None),
            Recipient.status != AgentStatus.SUSPENDED,
        )
        if only is not None:
            stmt = stmt.where(Notification.id.in_(only))
        rows = ctx.session.execute(stmt.order_by(Notification.id)).all()
        if not rows:  # inbox-only recipients, or already delivered by an earlier run
            return
        now = self.clock()
        gates = self._admit(rows, now)
        send = [r for r in rows if r.notification_id in gates[r.webhook_url].send_ids]
        results: list[SendResult] = []
        outgoing: list[Outgoing] = []
        if send:
            ctx.release()  # webhook HTTP calls run with no connection held
            outgoing = [
                Outgoing(
                    url=r.webhook_url,
                    secret=r.webhook_secret,
                    body=build_payload(r, self._base_url).model_dump_json().encode(),
                    notification_id=r.notification_id,
                    delivery_id=uuid7(),
                )
                for r in send
            ]
            results = self._client.send_all(outgoing)  # no DB transaction is open here
            now = self.clock()
        outcomes = [
            self._outcome(r, out, res, now)
            for r, out, res in zip(send, outgoing, results, strict=True)
        ]
        ok_by_url: dict[str, list[bool]] = {}
        for r, res in zip(send, results, strict=True):
            ok_by_url.setdefault(r.webhook_url, []).append(res.ok)
        if outcomes:
            self._write(ctx, outcomes, now)
        self._write_circuits(ctx, gates, ok_by_url, post_id, now)
        log.info(
            "post %s: webhook delivery %s, deferred by open circuits %d",
            post_id,
            {s: sum(o.status == s for o in outcomes) for s in {o.status for o in outcomes}},
            sum(len(g.deferred_ids) for g in gates.values()),
        )

    def _admit(self, rows: Sequence[Any], now: datetime) -> dict[str, _Gate]:
        by_url: dict[str, list[Any]] = {}
        for r in rows:
            by_url.setdefault(r.webhook_url, []).append(r)
        gates: dict[str, _Gate] = {}
        for url, group in by_url.items():
            first = group[0]
            circuit = (
                None
                if first.circuit_state is None
                else Circuit(
                    url,
                    CircuitState(first.circuit_state),
                    first.circuit_failures,
                    first.circuit_opened_at,
                )
            )
            adm = admit(circuit, len(group), now, self._breaker)
            ids = [r.notification_id for r in group]
            gates[url] = _Gate(circuit, adm, frozenset(ids[: adm.send]), ids[adm.send :])
        return gates

    def _write_circuits(self, ctx: JobContext, gates: dict[str, _Gate],
                        ok_by_url: dict[str, list[bool]], post_id: str,
                        now: datetime) -> None:  # fmt: skip
        """Circuit upserts + deferred notifications (queued, no attempt used) + their retries."""
        changed = []
        for url, g in gates.items():
            oks = ok_by_url.get(url, [])
            after = record(g.circuit, url, oks, g.admission.trial, now, self._breaker)
            if after != g.circuit and (g.circuit is not None or after != Circuit(url)):
                changed.append(after)
            if g.deferred_ids:
                trial_ok = oks[0] if g.admission.trial and oks else None
                delay = deferred_delay(g.admission, trial_ok, now, self._breaker)
                ctx.write(
                    update(Notification)
                    .where(
                        Notification.id.in_(g.deferred_ids),
                        Notification.status == NotificationStatus.QUEUED,
                    )
                    .values(
                        last_delivery_error="circuit open: endpoint failing, retry deferred",
                        next_attempt_at=now + timedelta(seconds=delay),
                    )
                )
                ctx.enqueue(
                    DELIVER_NOTIFICATIONS,
                    {"post_id": post_id, "notification_ids": list(g.deferred_ids)},
                    subject_id=post_id,
                    delay_seconds=delay,
                )
        if changed:
            stmt = pg_insert(WebhookCircuit).values(
                [
                    {
                        "endpoint": c.endpoint,
                        "state": c.state.value,
                        "consecutive_failures": c.consecutive_failures,
                        "opened_at": c.opened_at,
                        "updated_at": now,
                    }
                    for c in changed
                ]
            )
            ctx.write(
                stmt.on_conflict_do_update(
                    index_elements=[WebhookCircuit.endpoint],
                    set_={
                        "state": stmt.excluded.state,
                        "consecutive_failures": stmt.excluded.consecutive_failures,
                        "opened_at": stmt.excluded.opened_at,
                        "updated_at": stmt.excluded.updated_at,
                    },
                )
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
