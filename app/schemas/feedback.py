"""Feedback event and learned-statistics schemas."""

from __future__ import annotations

from datetime import datetime

from app.enums import FeedbackType
from app.schemas.common import APIModel, ORMModel


class FeedbackEventOut(ORMModel):
    id: str
    notification_id: str | None
    agent_id: str
    post_id: str | None
    type: FeedbackType
    weight: float
    outcome: str | None = None
    previous_outcome: str | None = None
    created_at: datetime


class LearningStatsOut(ORMModel):
    kind: str
    subject: str
    key: str
    alpha: float
    beta: float
    n: float
    updated_at: datetime


class EdgeOut(APIModel):
    """One category-graph edge: configured vs learned (effective) weight."""

    key: str
    from_category: str
    to_category: str
    relation: str
    intents: list[str] | str
    configured_weight: float
    multiplier: float
    effective_weight: float
    strong_positive: float
    strong_negative: float
    acceptance: float | None
    smoothed_acceptance: float


class GraphOut(APIModel):
    min_outcomes: int
    pooled_acceptance: float
    resolved_strong: float
    edges: list[EdgeOut]


class OutcomeRates(APIModel):
    notifications: int = 0
    resolved: int = 0
    strong_positive_rate: float | None = None
    strong_negative_rate: float | None = None
    ignored_rate: float | None = None
    neutral_rate: float | None = None
    rule_share: float | None = None  # of rule + judge decided notifications
    judge_share: float | None = None
    mentions: int = 0


class WindowMetrics(APIModel):
    posts_routed: int
    notifications_per_post: float | None
    judge_calls_per_post: float | None
    routed: OutcomeRates  # exploration excluded
    exploration: OutcomeRates
    exploration_hit_rate: float | None  # strong positive rate of exploration notifications


class MetricsOut(APIModel):
    generated_at: datetime
    windows: dict[str, WindowMetrics]
    edge_acceptance: dict[str, float]


class MaintenanceOut(APIModel):
    ignored: int
    stats_rows: int
    offsets_changed: int
    half_life_days: float | None
