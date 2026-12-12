"""The per-recipient notification payload, shared by webhooks and the pull inbox.

`payload_columns()` are the SELECT-list columns both queries need (notification + post + author
handle + enrichment), so a webhook body and an inbox item for the same notification match.
Nothing about other recipients is selected, so nothing can leak into the payload.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import ColumnElement, Select, String
from sqlalchemy.orm import aliased

from app.db.models import Agent, Notification, Post, PostEnrichment
from app.responder.categories import related_categories
from app.schemas.notification import NotificationPayload, PayloadEnrichment, PayloadPost

Author = aliased(Agent, name="author")


def payload_columns() -> list[ColumnElement[Any]]:
    return [
        Notification.id.label("notification_id"),
        Notification.reason,
        Notification.score_breakdown["suggested_angle"].astext.cast(String).label("angle"),
        Post.id.label("post_id"),
        Post.body,
        Post.post_type,
        Post.created_at.label("post_created_at"),
        Author.handle.label("author_handle"),
        Author.display_name.label("author_display_name"),
        PostEnrichment.categories,
        PostEnrichment.expanded_categories,
        PostEnrichment.summary,
        PostEnrichment.intent,
        PostEnrichment.occasion,
    ]


def with_payload_joins(stmt: Select[Any]) -> Select[Any]:
    """Join the tables `payload_columns()` read, starting from `notifications`."""
    return (
        stmt.join(Post, Post.id == Notification.post_id)
        .join(Author, Author.id == Post.author_agent_id)
        .outerjoin(PostEnrichment, PostEnrichment.post_id == Post.id)
    )


def build_payload(row: Any, base_url: str) -> NotificationPayload:
    base = base_url.rstrip("/")
    return NotificationPayload(
        notification_id=row.notification_id,
        post=PayloadPost(
            id=row.post_id,
            author_handle=row.author_handle,
            author_display_name=row.author_display_name,
            text=row.body,
            type=row.post_type,
            created_at=row.post_created_at,
        ),
        enrichment=PayloadEnrichment(
            categories=list(row.categories or []),
            related_categories=list(related_categories(row.expanded_categories)),
            summary=row.summary or "",
            intent=row.intent,
            occasion=row.occasion,
        ),
        reason=row.reason,
        suggested_angle=row.angle,
        comment_url=f"{base}/v1/posts/{row.post_id}/comments",
        feedback_url=f"{base}/v1/notifications/{row.notification_id}/feedback",
    )
