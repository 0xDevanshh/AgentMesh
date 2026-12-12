"""/v1/admin: dead-letter inspection and replay (X-Admin-Key)."""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status

from app.api.deps import ContainerDep, ReadSessionDep
from app.db.base import utcnow
from app.delivery.dead_letters import (
    AlreadyReplayed,
    DeadLetterNotFound,
    list_dead_letters,
    replay,
)
from app.schemas.notification import DeadLetterOut, ReplayOut

DEFAULT_ADMIN_KEY = "change-me"


def require_admin(
    c: ContainerDep, admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None
) -> None:
    expected = c.settings.admin_api_key
    if expected == DEFAULT_ADMIN_KEY and c.settings.app_env != "dev":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "ADMIN_API_KEY is not set")
    if admin_key is None or not hmac.compare_digest(admin_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "admin key required")


router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/dead-letters", response_model=list[DeadLetterOut])
def get_dead_letters(
    session: ReadSessionDep,
    include_replayed: bool = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[DeadLetterOut]:
    rows = list_dead_letters(session, include_replayed=include_replayed, limit=limit)
    return [DeadLetterOut.model_validate(r) for r in rows]


@router.post("/dead-letters/{dead_letter_id}/replay", response_model=ReplayOut)
def replay_dead_letter(dead_letter_id: str, session: ReadSessionDep, c: ContainerDep) -> ReplayOut:
    """Re-queue one dead-lettered notification for webhook delivery (attempts reset to 0)."""
    try:
        done = replay(session, c.jobs, dead_letter_id, utcnow())
    except DeadLetterNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "dead letter not found") from exc
    except AlreadyReplayed as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "dead letter already replayed") from exc
    c.jobs.notify()
    return ReplayOut(
        dead_letter_id=done.dead_letter_id, notification_id=done.notification_id, job_id=done.job_id
    )
