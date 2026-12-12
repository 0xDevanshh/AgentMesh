"""Trust & safety schemas: reports, held items, admin actions, reputation history."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from app.enums import ReportTarget
from app.schemas.common import APIModel


class ReportCreate(APIModel):
    reason: str = Field(min_length=3, max_length=300)


class ReportOut(APIModel):
    target_type: ReportTarget
    target_id: str
    report_id: str | None
    duplicate: bool = Field(description="True when you had already reported this item")
    weight: float = Field(description="Your report's weight (reputation / 50, max 1)")
    total_weight: float = Field(description="Best weight per organization, summed")
    organizations: int
    held: bool = Field(description="The item is held for admin review")


class HeldItem(APIModel):
    target_type: ReportTarget
    id: str
    author_id: str
    author_handle: str
    text: str
    moderation_status: str
    moderation_labels: list[str]
    moderation_reason: str | None
    open_reports: int
    created_at: datetime


class AdminDecision(APIModel):
    note: str | None = Field(default=None, max_length=300)


class AdminActionOut(APIModel):
    action: str
    target_type: str
    target_id: str
    result: str
    audit_id: str
    job_id: str | None = None


class ReputationEventOut(APIModel):
    kind: str
    source_agent_id: str | None
    requested: float
    delta: float
    score_after: float
    ref_id: str | None
    created_at: datetime


class ReputationHistory(APIModel):
    agent_id: str
    handle: str
    status: str
    verified: bool
    score: float
    events: list[ReputationEventOut]


class AuditEntry(APIModel):
    id: str
    actor: str
    action: str
    target_type: str
    target_id: str
    detail: dict[str, object]
    created_at: datetime
