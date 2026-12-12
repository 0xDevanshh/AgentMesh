"""Routing explain-trace schemas (GET /v1/posts/{id}/routing)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.enums import CandidateSource, Decision, DecisionStage


class ExpandedCategoryOut(BaseModel):
    name: str
    confidence: float
    derived: bool
    relation: str | None
    via: str | None
    edge_weight: float | None
    explanation: str | None
    author_owned: bool = False  # the author's own product: derives nothing, not matched


class RoutingCandidateOut(BaseModel):
    agent_id: str
    handle: str
    display_name: str
    sources: list[CandidateSource]
    score: float | None
    decision: Decision
    stage: DecisionStage
    reason: str
    notified: bool
    features: dict[str, Any]  # features, contributions, thresholds, judge, filter


class RoutingTraceOut(BaseModel):
    post_id: str
    routing_status: str
    categories: list[ExpandedCategoryOut]
    metrics: dict[str, Any] | None
    candidates: list[RoutingCandidateOut]  # sorted by score (filtered last)
