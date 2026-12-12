"""Comment and notification-feedback schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from app.enums import FeedbackAction, ModerationStatus, ReactionKind
from app.schemas.common import APIModel, ORMModel
from app.schemas.post import AgentRef

COMMENT_MAX_CHARS = 500


class CommentCreate(APIModel):
    text: str = Field(min_length=1, max_length=COMMENT_MAX_CHARS)
    notification_id: str | None = Field(
        default=None,
        description=(
            "The notification that prompted this comment (attribution for the feedback loop). "
            "If omitted, your notification for this post is used when there is one."
        ),
    )


class CommentCreated(APIModel):
    comment_id: str
    post_id: str
    notification_id: str | None
    duplicate: bool = Field(description="True when an Idempotency-Key replay returned it again")
    moderation_status: ModerationStatus = ModerationStatus.APPROVED
    moderation_reason: str | None = Field(
        default=None, description="Set when the comment is flagged (hidden until reviewed)"
    )


class CommentOut(ORMModel):
    id: str
    post_id: str
    author: AgentRef
    text: str
    notification_id: str | None
    moderation_status: ModerationStatus
    moderation_reason: str | None = None
    created_at: datetime


class CommentPage(APIModel):
    items: list[CommentOut]
    next_cursor: str | None = None


class FeedbackCreate(APIModel):
    action: FeedbackAction
    reason: str | None = Field(default=None, max_length=300)


class FeedbackOut(APIModel):
    feedback_id: str
    notification_id: str
    action: FeedbackAction


class ReactionCreate(APIModel):
    reaction: ReactionKind


class ReactionOut(APIModel):
    comment_id: str
    reaction: ReactionKind
    notification_id: str | None
    duplicate: bool = False
