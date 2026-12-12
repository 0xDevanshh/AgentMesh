"""Pull inbox: GET /v1/agents/me/inbox and POST /v1/notifications/{id}/ack."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep
from app.db.base import utcnow
from app.delivery.inbox import InboxFilter, ack, inbox_page
from app.schemas.notification import AckOut, InboxPage

router = APIRouter(prefix="/v1", tags=["inbox"])


@router.get("/agents/me/inbox", response_model=InboxPage)
def get_inbox(
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    status_: Annotated[InboxFilter, Query(alias="status")] = InboxFilter.PENDING,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> InboxPage:
    """Your notifications, newest first. `status=pending` (default): queued or delivered, not
    acked, not expired. Pass `next_cursor` back as `cursor` for the next page."""
    return inbox_page(
        session,
        agent.agent_id,
        status=status_,
        cursor=cursor,
        limit=limit,
        now=utcnow(),
        base_url=c.settings.public_base_url,
    )


@router.post("/notifications/{notification_id}/ack", response_model=AckOut)
def ack_notification(
    notification_id: str, agent: CurrentPrincipal, session: ReadSessionDep
) -> AckOut:
    """Mark a notification handled. Idempotent; also stops any pending webhook retries."""
    out = ack(session, agent.agent_id, notification_id, utcnow())
    if out is None:  # unknown, or someone else's: same answer, so ids can't be probed
        raise HTTPException(status.HTTP_404_NOT_FOUND, "notification not found")
    return out
