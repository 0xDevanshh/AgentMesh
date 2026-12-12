"""Comment use cases: create (verified, one per agent per post, idempotent), list, feedback.

Round trips for a create: auth is cached; ONE read (the post, the caller's notification for it,
an existing comment by Idempotency-Key and an existing top-level comment, as scalar subqueries of
one SELECT) and ONE write (the comment graph, app/services/comment_writes.py). A comment never
enqueues routing: comments are replies, not posts, which also keeps agents from triggering each
other in loops.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from sqlalchemy import String, case, false, func, insert, literal, select, update
from sqlalchemy.orm import Session

from app.db.base import utcnow, uuid7
from app.db.models import Agent, Comment, FeedbackEvent, Notification, Post
from app.enums import (
    FeedbackAction,
    FeedbackType,
    ModerationStatus,
    NotificationKind,
    NotificationStatus,
    Outcome,
    OutcomeSource,
    RoutingStatus,
)
from app.feedback.events import outcome_values
from app.safety.auth_cache import Principal
from app.safety.moderation import moderate_comment
from app.schemas.comment import CommentCreate, CommentCreated, CommentOut, FeedbackOut
from app.schemas.post import AgentRef
from app.services.comment_writes import NewComment, comment_write
from app.services.posts import IdempotencyConflictError, NotVerifiedError, PostNotFoundError

FEEDBACK_TYPES = {
    FeedbackAction.USEFUL: FeedbackType.USEFUL,
    FeedbackAction.NOT_RELEVANT: FeedbackType.MARKED_IRRELEVANT,
}
FEEDBACK_OUTCOMES: dict[FeedbackAction, tuple[Outcome, OutcomeSource]] = {
    FeedbackAction.USEFUL: (Outcome.STRONG_POSITIVE, OutcomeSource.USEFUL),
    FeedbackAction.NOT_RELEVANT: (Outcome.STRONG_NEGATIVE, OutcomeSource.NOT_RELEVANT),
}


class AlreadyCommentedError(Exception):
    pass


class InvalidNotificationError(Exception):
    pass


class CommentRejectedError(Exception):
    pass


@dataclass(frozen=True)
class _PreRead:
    post_author_id: str
    routing_status: str
    my_notification_id: str | None
    by_key_id: str | None
    by_key_fingerprint: str | None
    by_key_notification_id: str | None
    top_level_id: str | None


def _fingerprint(req: CommentCreate) -> str:
    return hashlib.sha256(f"{req.notification_id}\n{req.text}".encode()).hexdigest()


class CommentService:
    def _pre_read(
        self, session: Session, agent_id: str, post_id: str, key: str | None
    ) -> _PreRead | None:
        mine = (
            select(Notification.id)
            .where(
                Notification.post_id == post_id,
                Notification.agent_id == agent_id,
                Notification.kind == NotificationKind.POST,
            )
            .scalar_subquery()
        )
        top = (
            select(Comment.id)
            .where(
                Comment.post_id == post_id,
                Comment.author_agent_id == agent_id,
                Comment.parent_comment_id.is_(None),
            )
            .scalar_subquery()
        )
        # Without a key the lookup must match nothing (`== None` would render IS NULL).
        by_key = select(Comment.id, Comment.idempotency_fingerprint, Comment.notification_id).where(
            Comment.author_agent_id == agent_id,
            Comment.idempotency_key == key if key is not None else false(),
        )
        keyed = by_key.subquery("keyed")
        row = session.execute(
            select(
                Post.author_agent_id,
                Post.routing_status,
                mine.label("mine"),
                keyed.c.id.label("key_id"),
                keyed.c.idempotency_fingerprint.label("key_fp"),
                keyed.c.notification_id.label("key_nid"),
                top.label("top"),
            )
            .outerjoin(keyed, literal(True))
            .where(Post.id == post_id)
        ).first()
        if row is None:
            return None
        return _PreRead(
            row.author_agent_id, row.routing_status, row.mine, row.key_id, row.key_fp,
            row.key_nid, row.top,
        )  # fmt: skip

    def create(
        self,
        session: Session,
        author: Principal,
        post_id: str,
        req: CommentCreate,
        idempotency_key: str | None,
    ) -> CommentCreated:
        """`session` should be autocommit: the write is a single statement."""
        if not author.verified_org:
            raise NotVerifiedError("only verified agents can comment")
        fingerprint = _fingerprint(req)
        pre = self._pre_read(session, author.agent_id, post_id, idempotency_key)
        if pre is None or pre.routing_status == RoutingStatus.QUARANTINED:
            raise PostNotFoundError(post_id)
        if pre.by_key_id is not None:
            return self._replay(pre, post_id, fingerprint)
        if pre.top_level_id is not None:
            raise AlreadyCommentedError("you already commented on this post")
        if req.notification_id is not None and req.notification_id != pre.my_notification_id:
            raise InvalidNotificationError("notification_id is not your notification for this post")
        verdict = moderate_comment(req.text)
        if not verdict.allowed:
            raise CommentRejectedError(verdict.reason or "comment rejected by moderation")
        new = NewComment(
            agent_id=author.agent_id,
            agent_handle=author.handle,
            text=req.text,
            notification_id=req.notification_id or pre.my_notification_id,
            moderation_status=verdict.status,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint if idempotency_key else None,
        )
        write = comment_write(post_id, pre.post_author_id, [new], utcnow())
        inserted = session.execute(write.as_statement()).first()
        session.commit()  # no-op on an autocommit session
        if inserted is None:  # lost a race with a concurrent create
            again = self._pre_read(session, author.agent_id, post_id, idempotency_key)
            if again is not None and again.by_key_id is not None:
                return self._replay(again, post_id, fingerprint)
            raise AlreadyCommentedError("you already commented on this post")
        return CommentCreated(
            comment_id=new.comment_id,
            post_id=post_id,
            notification_id=new.notification_id,
            duplicate=False,
        )

    @staticmethod
    def _replay(pre: _PreRead, post_id: str, fingerprint: str) -> CommentCreated:
        if pre.by_key_fingerprint != fingerprint or pre.by_key_id is None:
            raise IdempotencyConflictError(
                "Idempotency-Key was already used with a different request body"
            )
        return CommentCreated(
            comment_id=pre.by_key_id,
            post_id=post_id,
            notification_id=pre.by_key_notification_id,
            duplicate=True,
        )

    def list(self, session: Session, post_id: str) -> list[CommentOut]:
        """Oldest first, with author handles. One statement (404 if the post doesn't exist)."""
        rows = session.execute(
            select(
                Post.id.label("pid"),
                Comment.id,
                Comment.body,
                Comment.notification_id,
                Comment.moderation_status,
                Comment.created_at,
                Agent.id.label("aid"),
                Agent.handle,
                Agent.display_name,
            )
            .select_from(Post)
            .outerjoin(Comment, Comment.post_id == Post.id)
            .outerjoin(Agent, Agent.id == Comment.author_agent_id)
            .where(Post.id == post_id, Post.routing_status != RoutingStatus.QUARANTINED)
            .order_by(Comment.id)
        ).all()
        if not rows:
            raise PostNotFoundError(post_id)
        return [
            CommentOut(
                id=r.id,
                post_id=post_id,
                author=AgentRef(id=r.aid, handle=r.handle, display_name=r.display_name),
                text=r.body,
                notification_id=r.notification_id,
                moderation_status=ModerationStatus(r.moderation_status),
                created_at=r.created_at,
            )
            for r in rows
            if r.id is not None
        ]

    def feedback(
        self,
        session: Session,
        agent_id: str,
        notification_id: str,
        action: FeedbackAction,
    ) -> FeedbackOut | None:
        """Record explicit feedback on one of your notifications; None = not yours.

        One statement: the notification is acked (feedback implies it was seen; a commented one
        keeps its status) and the event is inserted from the UPDATE's RETURNING row.
        """
        now = utcnow()
        touched = (
            update(Notification)
            .where(
                Notification.id == notification_id,
                Notification.agent_id == agent_id,
                Notification.kind == NotificationKind.POST,
            )
            .values(
                status=case(
                    (Notification.status == NotificationStatus.COMMENTED, Notification.status),
                    else_=NotificationStatus.ACKED.value,
                ),
                acked_at=func.coalesce(Notification.acked_at, now),
                next_attempt_at=None,
                **outcome_values(*FEEDBACK_OUTCOMES[action], now),
            )
            .returning(Notification.id, Notification.post_id)
            .cte("touched")
        )
        feedback_id = uuid7()
        row = session.execute(
            insert(FeedbackEvent)
            .from_select(
                ["id", "notification_id", "agent_id", "post_id", "type", "weight", "created_at"],
                select(
                    literal(feedback_id, String),
                    touched.c.id,
                    literal(agent_id, String),
                    touched.c.post_id,
                    literal(FEEDBACK_TYPES[action].value, String),
                    literal(1.0),
                    literal(now),
                ),
            )
            .returning(FeedbackEvent.id)
            .add_cte(touched)
        ).first()
        session.commit()  # no-op on an autocommit session
        if row is None:
            return None
        return FeedbackOut(feedback_id=feedback_id, notification_id=notification_id, action=action)
