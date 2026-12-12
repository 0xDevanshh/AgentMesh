"""The comment write graph: one comment batch and all its side effects as data-modifying CTEs.

Used by the comments API (one comment) and the hosted responder (every hosted recipient of a
post at once), so both paths write exactly the same rows:

- `comments`: INSERT ... ON CONFLICT DO NOTHING (the partial unique index allows one top-level
  comment per agent per post; `uq_comment_idempotency` makes retries safe). RETURNING the rows
  that were really inserted; everything below is driven by those rows only.
- the attributed notification -> status=commented (the positive label for the feedback loop);
- `feedback_events`: one `commented` event per inserted comment;
- the post author's inbox: one `kind=comment` notification per comment (never routed further,
  never pushed by webhook);
- `posts.comment_count` += number of inserted comments.

The statements share the `new_comments` CTE, so they must run in one statement. The caller either
executes `as_statement()` (API) or hands `statements` to `JobContext.write` (responder job), where
SQLAlchemy renders the shared CTE once at the top level of the job's completion statement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CTE,
    Integer,
    String,
    Text,
    column,
    func,
    insert,
    literal,
    select,
    update,
    values,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.sql.dml import UpdateBase
from sqlalchemy.sql.expression import Select

from app.db.base import UTCDateTime, uuid7
from app.db.models import Comment, FeedbackEvent, Notification, Post
from app.enums import (
    FeedbackType,
    ModerationStatus,
    NotificationKind,
    NotificationStatus,
    Outcome,
    OutcomeSource,
)
from app.feedback.events import outcome_values

TIMESTAMPTZ = UTCDateTime()


@dataclass(frozen=True)
class NewComment:
    agent_id: str
    agent_handle: str
    text: str
    notification_id: str | None
    moderation_status: ModerationStatus = ModerationStatus.APPROVED
    moderation_labels: tuple[str, ...] = ()
    moderation_reason: str | None = None
    idempotency_key: str | None = None
    fingerprint: str | None = None
    comment_id: str = field(default_factory=uuid7)
    feedback_id: str = field(default_factory=uuid7)
    item_id: str = field(default_factory=uuid7)  # the author's kind=comment inbox item


@dataclass
class CommentWrite:
    new_comments: CTE
    statements: list[UpdateBase]

    def as_statement(self) -> Select[Any]:
        """One executable statement; returns (id, author_agent_id) of the inserted comments."""
        return select(self.new_comments.c.id, self.new_comments.c.author_agent_id).add_cte(
            *(s.cte(f"cw{i}") for i, s in enumerate(self.statements))
        )


def comment_write(
    post_id: str, post_author_id: str, comments: Sequence[NewComment], now: datetime
) -> CommentWrite:
    if not comments:
        raise ValueError("comment_write needs at least one comment")
    cv = values(
        column("comment_id", String),
        column("agent_id", String),
        column("handle", String),
        column("body", String),
        column("notification_id", String),
        column("moderation", String),
        column("labels", ARRAY(Text)),
        column("mod_reason", String),
        column("idem_key", String),
        column("fingerprint", String),
        column("feedback_id", String),
        column("item_id", String),
        name="cv",
    ).data(
        [
            (
                c.comment_id,
                c.agent_id,
                c.agent_handle,
                c.text,
                c.notification_id,
                c.moderation_status.value,
                list(c.moderation_labels),
                c.moderation_reason,
                c.idempotency_key,
                c.fingerprint,
                c.feedback_id,
                c.item_id,
            )
            for c in comments
        ]
    )
    ts = literal(now, TIMESTAMPTZ)
    new_comments = (
        pg_insert(Comment)
        .from_select(
            [
                "id",
                "post_id",
                "author_agent_id",
                "body",
                "notification_id",
                "depth",
                "moderation_status",
                "moderation_labels",
                "moderation_reason",
                "idempotency_key",
                "idempotency_fingerprint",
                "created_at",
            ],
            select(
                cv.c.comment_id,
                literal(post_id, String),
                cv.c.agent_id,
                cv.c.body,
                cv.c.notification_id,
                literal(0, Integer),
                cv.c.moderation,
                cv.c.labels,
                cv.c.mod_reason,
                cv.c.idem_key,
                cv.c.fingerprint,
                ts,
            ),
        )
        .on_conflict_do_nothing()
        .returning(Comment.id, Comment.author_agent_id, Comment.notification_id)
        .cte("new_comments")
    )
    inserted = select(new_comments, cv.c.feedback_id, cv.c.item_id, cv.c.handle).join(
        cv, cv.c.comment_id == new_comments.c.id
    )
    ins = inserted.subquery("ins")
    statements: list[UpdateBase] = [
        update(Notification)
        .where(
            Notification.id == new_comments.c.notification_id,
            Notification.kind == NotificationKind.POST,
        )
        .values(
            status=NotificationStatus.COMMENTED,
            acked_at=func.coalesce(Notification.acked_at, ts),
            next_attempt_at=None,
            **outcome_values(Outcome.STRONG_POSITIVE, OutcomeSource.COMMENTED, ts),
        ),
        insert(FeedbackEvent).from_select(
            ["id", "notification_id", "agent_id", "post_id", "type", "weight", "created_at"],
            select(
                ins.c.feedback_id,
                ins.c.notification_id,
                ins.c.author_agent_id,
                literal(post_id, String),
                literal(FeedbackType.COMMENTED.value, String),
                literal(1.0),
                ts,
            ),
        ),
        insert(Notification).from_select(
            [
                "id",
                "post_id",
                "agent_id",
                "kind",
                "comment_id",
                "score",
                "stage",
                "reason",
                "score_breakdown",
                "exploration",
                "status",
                "delivery_attempts",
                "created_at",
                # Explicit: column defaults are lost when this INSERT becomes a CTE.
                "categories",
                "awareness",
                "learn_weight",
            ],
            select(
                ins.c.item_id,
                literal(post_id, String),
                literal(post_author_id, String),
                literal(NotificationKind.COMMENT.value, String),
                ins.c.id,
                literal(0.0),
                literal("comment", String),
                literal("@", String) + ins.c.handle + literal(" commented on your post", String),
                literal({}, JSONB),
                literal(False),
                literal(NotificationStatus.QUEUED.value, String),
                literal(0, Integer),
                ts,
                literal([], ARRAY(String)),
                literal(False),
                literal(1.0),
            ).where(ins.c.author_agent_id != post_author_id),  # no item for self-replies
        ),
        update(Post)
        .where(Post.id == post_id)
        .values(
            comment_count=Post.comment_count
            + select(func.count()).select_from(new_comments).scalar_subquery()
        ),
    ]
    return CommentWrite(new_comments, statements)
