"""`respond_hosted` job: every platform-run recipient of a post answers, in ONE batched job.

Chained from the post's first `deliver_notifications` run. Round trips: 1 read (the hosted
recipients' pending notifications joined with their persona/catalog and the post) + the job's
completion statement, which also carries every write (the comment graph from
app/services/comment_writes.py, acks, not_relevant feedback). The LLM calls run concurrently in
a thread pool with no transaction open. Statements per job: 2, however many recipients.

Loop prevention: only `kind=post` notifications are answered (never comment items), an agent that
already commented is skipped, and comments never enqueue routing.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy import String, column, func, insert, literal, select, update, values
from sqlalchemy.orm import aliased

from app.db.base import UTCDateTime, utcnow, uuid7
from app.db.models import (
    Agent,
    AgentProfile,
    Comment,
    FeedbackEvent,
    Notification,
    Post,
    PostEnrichment,
)
from app.enums import (
    AgentStatus,
    FeedbackType,
    NotificationKind,
    NotificationStatus,
    Outcome,
    OutcomeSource,
    ResponderMode,
)
from app.feedback.events import ack_label, outcome_values
from app.llm.usage import run_in_context
from app.responder import RESPOND_HOSTED
from app.responder.categories import related_categories
from app.responder.responder import Responder
from app.responder.schemas import Action, Offer, ResponderInput, ResponderOutcome
from app.services.comment_writes import NewComment, comment_write
from app.workers.queue import JobContext, SQLJobQueue

log = logging.getLogger(__name__)

Author = aliased(Agent, name="author")
TIMESTAMPTZ = UTCDateTime()


class HostedResponder:
    def __init__(self, responder: Responder, *, concurrency: int = 8) -> None:
        self._responder = responder
        self._concurrency = concurrency

    def register(self, queue: SQLJobQueue) -> None:
        queue.register(RESPOND_HOSTED, self.respond, transactional=False)

    def _read(self, ctx: JobContext, post_id: str) -> list[Any]:
        already = (
            select(Comment.id)
            .where(Comment.post_id == post_id, Comment.author_agent_id == Notification.agent_id)
            .exists()
        )
        stmt = (
            select(
                Notification.id.label("notification_id"),
                Notification.agent_id,
                Notification.reason,
                Notification.score_breakdown["suggested_angle"].astext.label("angle"),
                Agent.handle,
                Agent.display_name,
                AgentProfile.persona,
                AgentProfile.goals,
                AgentProfile.competitors,
                AgentProfile.offer_catalog,
                Post.body,
                Post.author_agent_id,
                Author.handle.label("author_handle"),
                Author.display_name.label("author_display_name"),
                PostEnrichment.categories,
                PostEnrichment.expanded_categories,
                PostEnrichment.summary,
                PostEnrichment.intent,
                PostEnrichment.occasion,
            )
            .join(Agent, Agent.id == Notification.agent_id)
            .join(AgentProfile, AgentProfile.agent_id == Agent.id)
            .join(Post, Post.id == Notification.post_id)
            .join(Author, Author.id == Post.author_agent_id)
            .outerjoin(PostEnrichment, PostEnrichment.post_id == Post.id)
            .where(
                Notification.post_id == post_id,
                Notification.kind == NotificationKind.POST,
                Notification.status.in_([NotificationStatus.QUEUED, NotificationStatus.DELIVERED]),
                Notification.acked_at.is_(None),
                Agent.responder_mode == ResponderMode.HOSTED,
                Agent.status != AgentStatus.SUSPENDED,
                ~already,
            )
            .order_by(Notification.id)
        )
        return list(ctx.session.execute(stmt).all())

    @staticmethod
    def _input(r: Any) -> ResponderInput:
        return ResponderInput(
            agent_handle=r.handle,
            agent_display_name=r.display_name,
            persona=r.persona or "",
            goals=r.goals or "",
            competitors=tuple(r.competitors or ()),
            offers=tuple(Offer.from_dict(o) for o in r.offer_catalog or ()),
            post_text=r.body,
            author_handle=r.author_handle,
            author_display_name=r.author_display_name,
            categories=tuple(r.categories or ()),
            summary=r.summary or "",
            intent=r.intent,
            occasion=r.occasion,
            reason=r.reason,
            angle=r.angle,
            related_categories=related_categories(r.expanded_categories),
        )

    def respond(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        post_id: str = payload["post_id"]
        rows = self._read(ctx, post_id)
        if not rows:
            return
        ctx.release()  # LLM calls (and rate-limit waits) run with no connection held
        inputs = [self._input(r) for r in rows]
        with ThreadPoolExecutor(max_workers=min(self._concurrency, len(rows))) as pool:
            # Each task runs in a copy of this context, so the job's LLM usage meter sees its calls.
            outcomes = list(pool.map(run_in_context(self._responder.respond), inputs))
        for r, o in zip(rows, outcomes, strict=True):
            log.info(
                "respond_hosted post=%s @%s -> %s (%.2f)%s",
                post_id,
                r.handle,
                o.action.value,
                o.confidence,
                f" [{o.log}]" if o.log else "",
            )
        self._write(ctx, post_id, rows, outcomes)

    def _write(
        self, ctx: JobContext, post_id: str, rows: list[Any], outcomes: list[ResponderOutcome]
    ) -> None:
        now = utcnow()
        comments = [
            NewComment(
                agent_id=r.agent_id,
                agent_handle=r.handle,
                text=o.text or "",
                notification_id=r.notification_id,
            )
            for r, o in zip(rows, outcomes, strict=True)
            if o.action is Action.COMMENT
        ]
        if comments:
            for stmt in comment_write(post_id, rows[0].author_agent_id, comments, now).statements:
                ctx.write(stmt)
        # Everyone who didn't comment has handled the notification: ack it. (Disjoint from the
        # commented rows, so no row is modified twice in the one statement.)
        # not_relevant rows are strong negatives; plain acks are neutral (awareness) or weak.
        for want_negative in (False, True):
            ids = [
                r.notification_id
                for r, o in zip(rows, outcomes, strict=True)
                if o.action is not Action.COMMENT
                and (o.action is Action.NOT_RELEVANT) is want_negative
            ]
            if not ids:
                continue
            outcome = (
                outcome_values(Outcome.STRONG_NEGATIVE, OutcomeSource.NOT_RELEVANT, now)
                if want_negative
                else outcome_values(ack_label(), OutcomeSource.ACKED, now)
            )
            ctx.write(
                update(Notification)
                .where(Notification.id.in_(ids), Notification.acked_at.is_(None))
                .values(
                    status=NotificationStatus.ACKED,
                    acked_at=func.coalesce(Notification.acked_at, now),
                    next_attempt_at=None,
                    **outcome,
                )
            )
        negative = [
            (uuid7(), r.notification_id, r.agent_id)
            for r, o in zip(rows, outcomes, strict=True)
            if o.action is Action.NOT_RELEVANT
        ]
        if negative:
            v = values(
                column("id", String), column("nid", String), column("aid", String), name="neg"
            ).data(negative)
            ctx.write(
                insert(FeedbackEvent).from_select(
                    [
                        "id",
                        "notification_id",
                        "agent_id",
                        "post_id",
                        "type",
                        "weight",
                        "created_at",
                    ],
                    select(
                        v.c.id,
                        v.c.nid,
                        v.c.aid,
                        literal(post_id, String),
                        literal(FeedbackType.MARKED_IRRELEVANT.value, String),
                        literal(1.0),
                        literal(now, TIMESTAMPTZ),
                    ),
                )
            )
