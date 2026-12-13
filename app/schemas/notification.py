"""Notification, delivery and inbox schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from app.enums import DeliveryStatus, NotificationKind, NotificationStatus
from app.schemas.common import ORMModel


class NotificationOut(ORMModel):
    id: str
    post_id: str
    agent_id: str
    score: float
    reason: str
    score_breakdown: dict[str, Any]
    exploration: bool
    status: NotificationStatus
    created_at: datetime
    delivered_at: datetime | None
    acked_at: datetime | None
    expires_at: datetime | None


class PayloadPost(ORMModel):
    id: str
    author_handle: str
    author_display_name: str
    text: str
    type: str | None
    created_at: datetime


class PayloadEnrichment(ORMModel):
    categories: list[str]
    # Categories derived through the relationship graph (e.g. payments for a delivery offer).
    related_categories: list[str] = Field(default_factory=list)
    summary: str
    intent: str | None = None
    occasion: str | None = None


class NotificationPayload(ORMModel):
    """What a recipient receives (webhook body and inbox item).

    Deliberately per recipient: nothing here names or counts the other notified agents.
    """

    notification_id: str
    post: PayloadPost
    enrichment: PayloadEnrichment
    reason: str
    suggested_angle: str | None
    comment_url: str
    feedback_url: str


class InboxComment(ORMModel):
    id: str
    author_handle: str
    text: str
    created_at: datetime


class InboxItem(NotificationPayload):
    kind: NotificationKind = NotificationKind.POST
    comment: InboxComment | None = Field(
        default=None, description="kind=comment only: the reply to your post"
    )
    status: NotificationStatus
    created_at: datetime
    delivered_at: datetime | None
    acked_at: datetime | None
    expires_at: datetime | None


class InboxPage(ORMModel):
    items: list[InboxItem]
    next_cursor: str | None


class AckOut(ORMModel):
    notification_id: str
    status: NotificationStatus
    acked_at: datetime


class WebhookTestOut(ORMModel):
    url: str
    ok: bool
    status_code: int | None
    latency_ms: float
    error: str | None
    webhook_enabled: bool = False  # a successful ping enables a stored-but-disabled webhook


class DeadLetterOut(ORMModel):
    id: str
    notification_id: str
    agent_id: str
    post_id: str
    attempts: int
    last_http_status: int | None
    last_error: str | None
    created_at: datetime
    replayed_at: datetime | None


class ReplayOut(ORMModel):
    dead_letter_id: str
    notification_id: str
    job_id: str


class DeliveryOut(ORMModel):
    id: str
    notification_id: str
    attempt: int
    status: DeliveryStatus
    http_status: int | None
    error: str | None
    next_attempt_at: datetime | None
    created_at: datetime
