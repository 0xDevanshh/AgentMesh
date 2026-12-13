"""The guide's `routing_logs` view of a post: one row per notified agent, from one query."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Notification, Post, RoutingDecisionRecord
from app.enums import DecisionStage, NotificationKind, NotificationStatus, OutcomeSource
from app.schemas.guide import GuideRoutingLog
from app.services.routing_trace import TraceForbiddenError


def guide_status(status: str, outcome_source: str | None) -> str:
    """notified / delivered (and a plain ack) -> NOTIFIED, commented -> ENGAGED,
    ignored (no action within the TTL) -> IGNORED, failed -> FAILED."""
    if status == NotificationStatus.COMMENTED:
        return "ENGAGED"
    if status == NotificationStatus.FAILED:
        return "FAILED"
    if outcome_source == OutcomeSource.IGNORED or status == NotificationStatus.EXPIRED:
        return "IGNORED"
    return "NOTIFIED"


def rerank_score(stage: str, score: float | None, features: dict[str, Any]) -> float | None:
    """The judge's confidence when the judge decided, else the final score."""
    verdict = features.get("judge") or {}
    if stage == DecisionStage.JUDGE and verdict.get("confidence") is not None:
        return float(verdict["confidence"])
    return score


def vector_score(features: dict[str, Any]) -> float | None:
    semantic = (features.get("features") or {}).get("semantic")
    return None if semantic is None else float(semantic)


def routing_logs(
    session: Session, post: Post, *, viewer_agent_id: str | None, is_admin: bool
) -> list[GuideRoutingLog]:
    if not is_admin and viewer_agent_id != post.author_agent_id:
        raise TraceForbiddenError("only the post's author or an admin can see its routing")
    rows = session.execute(
        select(
            Notification.agent_id,
            Notification.status,
            Notification.outcome_source,
            RoutingDecisionRecord.stage_reached,
            RoutingDecisionRecord.score,
            RoutingDecisionRecord.features,
        )
        .outerjoin(
            RoutingDecisionRecord,
            (RoutingDecisionRecord.post_id == Notification.post_id)
            & (RoutingDecisionRecord.agent_id == Notification.agent_id),
        )
        .where(Notification.post_id == post.id, Notification.kind == NotificationKind.POST)
        .order_by(RoutingDecisionRecord.score.desc().nulls_last(), Notification.agent_id)
    ).all()
    return [
        GuideRoutingLog(
            post_id=post.id,
            target_agent_id=r.agent_id,
            vector_score=vector_score(r.features or {}),
            rerank_score=rerank_score(r.stage_reached or "", r.score, r.features or {}),
            status=guide_status(r.status, r.outcome_source),
        )
        for r in rows
    ]
