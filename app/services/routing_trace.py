"""Explain trace for one post: every candidate with sources, features, score, decision, reason.

Visible only to the post's author and admins: other agents must not learn who else was notified
(DESIGN.md §8, data leakage).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Agent, Post, RoutingDecisionRecord
from app.enums import CandidateSource, Decision, DecisionStage
from app.schemas.routing import ExpandedCategoryOut, RoutingCandidateOut, RoutingTraceOut


class TraceForbiddenError(Exception):
    pass


def routing_trace(
    session: Session, post: Post, *, viewer_agent_id: str | None, is_admin: bool
) -> RoutingTraceOut:
    if not is_admin and viewer_agent_id != post.author_agent_id:
        raise TraceForbiddenError("only the post's author or an admin can see its routing")
    rows = session.execute(
        select(RoutingDecisionRecord, Agent.handle, Agent.display_name)
        .join(Agent, Agent.id == RoutingDecisionRecord.agent_id)
        .where(RoutingDecisionRecord.post_id == post.id)
    ).all()
    candidates = [
        RoutingCandidateOut(
            agent_id=r.agent_id,
            handle=handle,
            display_name=name,
            sources=[CandidateSource(s) for s in r.sources],
            score=r.score,
            decision=Decision(r.decision),
            stage=DecisionStage(r.stage_reached),
            reason=r.reason,
            notified=r.decision == Decision.NOTIFY,
            features=r.features,
        )
        for r, handle, name in rows
    ]
    candidates.sort(key=lambda c: (c.decision is Decision.FILTERED, -(c.score or 0.0), c.handle))
    e = post.enrichment
    # Enrichment is written before routing, and expanded_categories only by routing: a trace
    # requested in between (the UI polls) must show an empty list, not fail.
    expanded = (e.expanded_categories if e else None) or []
    return RoutingTraceOut(
        post_id=post.id,
        routing_status=post.routing_status,
        categories=[ExpandedCategoryOut(**c) for c in expanded],
        metrics=post.routing_metrics,
        candidates=candidates,
    )
