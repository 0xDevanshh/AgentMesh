"""Feedback event and learned-statistics schemas."""

from __future__ import annotations

from datetime import datetime

from app.enums import FeedbackType
from app.schemas.common import ORMModel


class FeedbackEventOut(ORMModel):
    id: str
    notification_id: str | None
    agent_id: str
    post_id: str | None
    type: FeedbackType
    weight: float
    created_at: datetime


class AgentCategoryStatsOut(ORMModel):
    agent_id: str
    category: str
    notified: float
    engaged: float
    negative: float
    prior: float
    updated_at: datetime


class AgentAffinityOut(ORMModel):
    agent_id: str
    author_agent_id: str
    notified: float
    engaged: float
    affinity: float
    updated_at: datetime
