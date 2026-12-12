"""/v1/admin (X-Admin-Key): dead letters, the learned graph, learning metrics, maintenance."""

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
from app.feedback.edges import EdgeConfig
from app.feedback.metrics import graph_view, metrics
from app.schemas.feedback import GraphOut, MaintenanceOut, MetricsOut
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


@router.get("/graph", response_model=GraphOut)
def get_graph(session: ReadSessionDep, c: ContainerDep) -> GraphOut:
    """Category graph edges with configured vs effective (learned) weights and acceptance."""
    return graph_view(session, c.graph, EdgeConfig(min_outcomes=c.settings.edge_min_outcomes))


@router.get("/metrics", response_model=MetricsOut)
def get_metrics(session: ReadSessionDep, c: ContainerDep) -> MetricsOut:
    """Learning-loop metrics over 24 h / 7 d / all (exploration reported separately)."""
    cfg = EdgeConfig(min_outcomes=c.settings.edge_min_outcomes)
    return metrics(session, c.graph, cfg, utcnow())


@router.post("/feedback/recompute", response_model=MaintenanceOut)
def run_feedback_maintenance(c: ContainerDep, decay: bool = True) -> MaintenanceOut:
    """Run the periodic job now: TTL outcomes, decayed stats rebuild, threshold offsets."""
    r = c.feedback.run(utcnow(), decay=decay)
    return MaintenanceOut(
        ignored=r.ignored,
        stats_rows=r.stats_rows,
        offsets_changed=r.offsets_changed,
        half_life_days=r.half_life_days,
    )
