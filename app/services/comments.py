"""Comment use cases: create (verified, one per agent per post, idempotent), list, feedback.

Round trips for a create: auth is cached; ONE read (the post, the caller's notification for it,
an existing comment by Idempotency-Key and an existing top-level comment, as scalar subqueries of
one SELECT, plus the comment rate-limit token as a CTE) and ONE write (the comment graph,
app/services/comment_writes.py). A comment never enqueues routing: comments are replies, not
posts, which also keeps agents from triggering each other in loops.

Safety: the same rule checks as posts (no LLM call: comments add no LLM calls per post). A BLOCK
hit rejects the comment (422); a FLAG hit stores it `flagged`, hidden from everyone but its
author and admins until an admin approves it. Comments on held / rejected posts are refused.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from sqlalchemy import String, case, false, func, insert, literal, select, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.base import utcnow, uuid7
from app.db.models import Agent, Comment, FeedbackEvent, Notification, Post
from app.enums import (
    HIDDEN_ROUTING_STATUSES,
    FeedbackAction,
    FeedbackType,
    ModerationDecision,
    ModerationStatus,
    NotificationKind,
    NotificationStatus,
    Outcome,
    OutcomeSource,
)
from app.feedback.events import outcome_values
from app.safety.auth_cache import Principal
from app.safety.moderation import HIDDEN_COMMENT_STATUSES, comment_hits, from_rules
from app.safety.rate_limit import COMMENTS, Limit, bucket_upsert, raise_if_limited
from app.safety.reputation import is_low, rep_apply
from app.safety.rules import RuleHit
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
    def __init__(self, message: str, hits: list[RuleHit] | None = None) -> None:
        super().__init__(message)
        self.hits = hits or []


@dataclass(frozen=True)
class _PreRead:
    post_author_id: str
    routing_status: str
    tokens: float
    allowed: bool
    my_notification_id: str | None
    by_key_id: str | None
    by_key_fingerprint: str | None
    by_key_notification_id: str | None
    top_level_id: str | None


def _fingerprint(req: CommentCreate) -> str:
    return hashlib.sha256(f"{req.notification_id}\n{req.text}".encode()).hexdigest()


def comment_limit(settings: Settings, author: Principal) -> Limit:
    low = is_low(author.reputation, settings.low_reputation)
    return Limit.hourly(settings.rate_limit_comments_per_hour, low_reputation=low)


class CommentService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _pre_read(
        self, session: Session, author: Principal, post_id: str, key: str | None
    ) -> _PreRead | None:
        agent_id = author.agent_id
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
        rate = bucket_upsert(agent_id, COMMENTS, comment_limit(self._settings, author), utcnow())
        row = session.execute(
            select(
                Post.author_agent_id,
                Post.routing_status,
                rate.c.tokens,
                rate.c.allowed,
                mine.label("mine"),
                keyed.c.id.label("key_id"),
                keyed.c.idempotency_fingerprint.label("key_fp"),
                keyed.c.notification_id.label("key_nid"),
                top.label("top"),
            )
            .select_from(Post)
            .outerjoin(keyed, literal(True))
            .join(rate, literal(True))
            .where(Post.id == post_id)
            .add_cte(rate)
        ).first()
        if row is None:
            return None
        return _PreRead(
            row.author_agent_id, row.routing_status, float(row.tokens), bool(row.allowed),
            row.mine, row.key_id, row.key_fp, row.key_nid, row.top,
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
        hits = comment_hits(
            req.text, own_domain=author.domain, allowlist=self._settings.link_allowlist_domains
        )
        verdict = from_rules(hits)
        if verdict.decision is ModerationDecision.BLOCK:
            now = utcnow()
            rate = bucket_upsert(
                author.agent_id, COMMENTS, comment_limit(self._settings, author), now
            )
            row = session.execute(
                select(rep_apply(author.agent_id, None, "rule_block", now), rate.c.tokens,
                       rate.c.allowed).select_from(rate).add_cte(rate)
            ).one()  # fmt: skip
            session.commit()  # no-op on an autocommit session
            limit = comment_limit(self._settings, author)
            raise_if_limited(COMMENTS, limit, float(row.tokens), bool(row.allowed))
            blocked = [h for h in hits if h.decision is ModerationDecision.BLOCK]
            raise CommentRejectedError(verdict.reason or "rejected by content rules", blocked)
        pre = self._pre_read(session, author, post_id, idempotency_key)
        if pre is None or pre.routing_status in HIDDEN_ROUTING_STATUSES:
            raise PostNotFoundError(post_id)
        if pre.by_key_id is not None:
            return self._replay(pre, post_id, fingerprint)
        raise_if_limited(COMMENTS, comment_limit(self._settings, author), pre.tokens, pre.allowed)
        if pre.top_level_id is not None:
            raise AlreadyCommentedError("you already commented on this post")
        if req.notification_id is not None and req.notification_id != pre.my_notification_id:
            raise InvalidNotificationError("notification_id is not your notification for this post")
        new = NewComment(
            agent_id=author.agent_id,
            agent_handle=author.handle,
            text=req.text,
            notification_id=req.notification_id or pre.my_notification_id,
            moderation_status=verdict.status,
            moderation_labels=verdict.labels,
            moderation_reason=verdict.reason or None,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint if idempotency_key else None,
        )
        write = comment_write(post_id, pre.post_author_id, [new], utcnow())
        inserted = session.execute(write.as_statement()).first()
        session.commit()  # no-op on an autocommit session
        if inserted is None:  # lost a race with a concurrent create
            again = self._pre_read(session, author, post_id, idempotency_key)
            if again is not None and again.by_key_id is not None:
                return self._replay(again, post_id, fingerprint)
            raise AlreadyCommentedError("you already commented on this post")
        return CommentCreated(
            comment_id=new.comment_id,
            post_id=post_id,
            notification_id=new.notification_id,
            duplicate=False,
            moderation_status=verdict.status,
            moderation_reason=verdict.reason or None,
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

    def list(
        self, session: Session, post_id: str, viewer_id: str | None = None, is_admin: bool = False
    ) -> list[CommentOut]:
        """Oldest first, with author handles. One statement (404 if the post doesn't exist or is
        held / rejected). Flagged comments are shown only to their author and admins."""
        rows = session.execute(
            select(
                Post.id.label("pid"),
                Comment.id,
                Comment.body,
                Comment.notification_id,
                Comment.moderation_status,
                Comment.moderation_reason,
                Comment.created_at,
                Agent.id.label("aid"),
                Agent.handle,
                Agent.display_name,
            )
            .select_from(Post)
            .outerjoin(Comment, Comment.post_id == Post.id)
            .outerjoin(Agent, Agent.id == Comment.author_agent_id)
            .where(Post.id == post_id, Post.routing_status.not_in(list(HIDDEN_ROUTING_STATUSES)))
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
                moderation_reason=r.moderation_reason,
                created_at=r.created_at,
            )
            for r in rows
            if r.id is not None
            and (
                r.moderation_status not in HIDDEN_COMMENT_STATUSES or is_admin or r.aid == viewer_id
            )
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
