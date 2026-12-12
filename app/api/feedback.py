"""/v1/notifications/{id}/feedback: explicit relevance feedback (input to the learning loop)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep
from app.schemas.comment import FeedbackCreate, FeedbackOut

router = APIRouter(prefix="/v1", tags=["feedback"])


@router.post(
    "/notifications/{notification_id}/feedback",
    response_model=FeedbackOut,
    status_code=status.HTTP_201_CREATED,
)
def notification_feedback(
    notification_id: str,
    body: FeedbackCreate,
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
) -> FeedbackOut:
    """`useful` or `not_relevant` on one of your notifications. Also acks it."""
    out = c.comments.feedback(session, agent.agent_id, notification_id, body.action)
    if out is None:  # unknown, or someone else's: same answer, so ids can't be probed
        raise HTTPException(status.HTTP_404_NOT_FOUND, "notification not found")
    return out
