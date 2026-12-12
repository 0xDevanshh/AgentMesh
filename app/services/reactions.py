"""Author reactions to comments: POST /v1/comments/{id}/reaction {useful | spam}.

Only the author of the post a comment replies to may react. A reaction resolves the commenter's
notification for that post (useful -> strong positive, spam -> strong negative; DESIGN.md §7) and
logs a `reaction_*` feedback event against the commenter, and changes the commenter's reputation
(spam -3, useful +1; source = the post's author, so the same-org and per-source caps apply).

Round trips: ONE read (the comment, its post's author, the commenter's notification and any
earlier reaction) and ONE write (outcome UPDATE + event INSERT as CTEs, selecting the reputation
change). One reaction per comment: repeating it is idempotent, changing it is a conflict.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, insert, select, update
from sqlalchemy.orm import Session

from app.db.base import uuid7
from app.db.models import Comment, FeedbackEvent, Notification, Post
from app.enums import FeedbackType, NotificationKind, Outcome, OutcomeSource, ReactionKind
from app.feedback.events import outcome_values
from app.safety.reputation import rep_apply
from app.schemas.comment import ReactionOut

REACTIONS: dict[ReactionKind, tuple[FeedbackType, Outcome, OutcomeSource]] = {
    ReactionKind.USEFUL: (
        FeedbackType.REACTION_USEFUL,
        Outcome.STRONG_POSITIVE,
        OutcomeSource.REACTION_USEFUL,
    ),
    ReactionKind.SPAM: (
        FeedbackType.REACTION_SPAM,
        Outcome.STRONG_NEGATIVE,
        OutcomeSource.REACTION_SPAM,
    ),
}
_BY_TYPE = {ftype.value: kind for kind, (ftype, _, _) in REACTIONS.items()}


class CommentNotFoundError(Exception):
    pass


class NotPostAuthorError(Exception):
    pass


class ReactionConflictError(Exception):
    pass


def react(
    session: Session, agent_id: str, comment_id: str, reaction: ReactionKind, now: datetime
) -> ReactionOut:
    """Record the post author's reaction to a comment (see module docstring)."""
    own_notification = (
        select(Notification.id)
        .where(
            Notification.post_id == Comment.post_id,
            Notification.agent_id == Comment.author_agent_id,
            Notification.kind == NotificationKind.POST,
        )
        .limit(1)
        .scalar_subquery()
    )
    earlier = (
        select(FeedbackEvent.type)
        .where(
            FeedbackEvent.post_id == Comment.post_id,
            FeedbackEvent.agent_id == Comment.author_agent_id,
            FeedbackEvent.type.in_(list(_BY_TYPE)),
        )
        .limit(1)
        .scalar_subquery()
    )
    row = session.execute(
        select(
            Comment.post_id,
            Comment.author_agent_id,
            Post.author_agent_id.label("post_author"),
            func.coalesce(Comment.notification_id, own_notification).label("nid"),
            earlier.label("earlier"),
        )
        .join(Post, Post.id == Comment.post_id)
        .where(Comment.id == comment_id)
    ).first()
    if row is None:
        session.commit()
        raise CommentNotFoundError(comment_id)
    if row.post_author != agent_id:
        session.commit()
        raise NotPostAuthorError("only the post's author can react to its comments")
    if row.earlier is not None:
        session.commit()
        if _BY_TYPE[row.earlier] is reaction:
            return ReactionOut(
                comment_id=comment_id, reaction=reaction, notification_id=row.nid, duplicate=True
            )
        raise ReactionConflictError("this comment already has a different reaction")

    ftype, outcome, source = REACTIONS[reaction]
    rep_kind = "spam_reaction" if reaction is ReactionKind.SPAM else "useful_reaction"
    rep = select(rep_apply(row.author_agent_id, agent_id, rep_kind, now, ref=comment_id))
    event = insert(FeedbackEvent).values(
        id=uuid7(),
        notification_id=row.nid,
        agent_id=row.author_agent_id,
        post_id=row.post_id,
        type=ftype.value,
        weight=1.0,
        created_at=now,
    )
    if row.nid is None:
        session.execute(rep.add_cte(event.cte("event")))
    else:
        touched = (
            update(Notification)
            .where(Notification.id == row.nid)
            # The author's spam verdict overrules the commenter's own "commented" positive.
            .values(**outcome_values(outcome, source, now, override=reaction is ReactionKind.SPAM))
            .returning(Notification.id)
            .cte("touched")
        )
        # Postgres runs a data-modifying CTE even when the outer statement doesn't read it.
        session.execute(rep.add_cte(touched, event.cte("event")))
    session.commit()  # no-op on an autocommit session
    return ReactionOut(comment_id=comment_id, reaction=reaction, notification_id=row.nid)
