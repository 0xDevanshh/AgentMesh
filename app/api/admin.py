"""/v1/admin (X-Admin-Key): dead letters, the learned graph, learning metrics, maintenance, and
trust & safety (held items, approve / reject, suspend / unsuspend, verify, reputation history,
audit log). `X-Admin-Actor` names the person acting (recorded in the audit log)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import ContainerDep, ReadSessionDep
from app.container import Container
from app.db.base import utcnow
from app.db.models import AuditLog
from app.delivery.dead_letters import (
    AlreadyReplayed,
    DeadLetterNotFound,
    list_dead_letters,
    replay,
)
from app.enums import ReportTarget
from app.feedback.edges import EdgeConfig
from app.feedback.metrics import graph_view, metrics
from app.safety.admin_key import admin_key_matches, admin_key_problem
from app.schemas.dev import DemoResetOut
from app.schemas.feedback import GraphOut, MaintenanceOut, MetricsOut
from app.schemas.notification import DeadLetterOut, ReplayOut
from app.schemas.safety import (
    AdminActionOut,
    AdminDecision,
    AuditEntry,
    HeldItem,
    ReputationHistory,
)
from app.services import admin, demo_reset


def require_admin(
    c: ContainerDep, admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None
) -> None:
    problem = admin_key_problem(c.settings)
    if problem is not None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, problem)
    if admin_key is None or not admin_key_matches(c.settings, admin_key):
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


# ---- trust & safety (every action is written to audit_log) ----

AdminActor = Annotated[str, Header(alias="X-Admin-Actor", max_length=64)]


@router.get("/held", response_model=list[HeldItem])
def get_held(
    session: ReadSessionDep, limit: Annotated[int, Query(ge=1, le=500)] = 100
) -> list[HeldItem]:
    """Posts and comments held for review (flagged by moderation, coordinated spam or reports)."""
    return admin.held_items(session, limit)


def _decide(
    c: Container, session: Session, target: ReportTarget, target_id: str, approve: bool,
    actor: str, body: AdminDecision | None,
) -> AdminActionOut:  # fmt: skip
    try:
        out = admin.decide(
            session, c.jobs, target, target_id, approve=approve, actor=actor,
            note=body.note if body else None, now=utcnow(),
        )  # fmt: skip
    except admin.TargetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    c.agents.notify_changed()  # reputation moved: refresh the catalog / auth caches
    return out


@router.post("/posts/{post_id}/approve", response_model=AdminActionOut)
def approve_post(
    post_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    """Approve a held post: it is routed (or reappears, if it was held after routing)."""
    return _decide(c, session, ReportTarget.POST, post_id, True, actor, body)


@router.post("/posts/{post_id}/reject", response_model=AdminActionOut)
def reject_post(
    post_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    return _decide(c, session, ReportTarget.POST, post_id, False, actor, body)


@router.post("/comments/{comment_id}/approve", response_model=AdminActionOut)
def approve_comment(
    comment_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    return _decide(c, session, ReportTarget.COMMENT, comment_id, True, actor, body)


@router.post("/comments/{comment_id}/reject", response_model=AdminActionOut)
def reject_comment(
    comment_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    return _decide(c, session, ReportTarget.COMMENT, comment_id, False, actor, body)


def _agent_action(c: Container, fn: Callable[[], AdminActionOut]) -> AdminActionOut:
    try:
        out = fn()
    except admin.TargetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    c.agents.notify_changed()  # status / verification: the auth cache must not serve stale
    return out


@router.post("/agents/{agent_id}/suspend", response_model=AdminActionOut)
def suspend_agent(
    agent_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    note = body.note if body else None
    return _agent_action(c, lambda: admin.set_suspended(
        session, agent_id, suspended=True, actor=actor, note=note, now=utcnow()))  # fmt: skip


@router.post("/agents/{agent_id}/unsuspend", response_model=AdminActionOut)
def unsuspend_agent(
    agent_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    note = body.note if body else None
    return _agent_action(c, lambda: admin.set_suspended(
        session, agent_id, suspended=False, actor=actor, note=note, now=utcnow()))  # fmt: skip


@router.post("/agents/{agent_id}/verify", response_model=AdminActionOut)
def verify_agent(
    agent_id: str, session: ReadSessionDep, c: ContainerDep,
    body: AdminDecision | None = None, actor: AdminActor = "admin",
) -> AdminActionOut:  # fmt: skip
    """Fallback for companies that can't publish the DNS TXT record."""
    note = body.note if body else None
    return _agent_action(c, lambda: admin.verify_agent(
        session, agent_id, actor=actor, note=note, now=utcnow()))  # fmt: skip


@router.get("/agents/{agent_id}/reputation", response_model=ReputationHistory)
def get_reputation(agent_id: str, session: ReadSessionDep) -> ReputationHistory:
    try:
        return admin.reputation_history(session, agent_id)
    except admin.TargetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@router.get("/audit", response_model=list[AuditEntry])
def get_audit(
    session: ReadSessionDep, limit: Annotated[int, Query(ge=1, le=500)] = 100
) -> list[AuditEntry]:
    rows = session.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)).all()
    return [
        AuditEntry(
            id=r.id, actor=r.actor, action=r.action, target_type=r.target_type,
            target_id=r.target_id, detail=dict(r.detail or {}), created_at=r.created_at,
        )
        for r in rows
    ]  # fmt: skip


@router.post("/demo/reset", response_model=DemoResetOut)
def reset_demo(c: ContainerDep, actor: AdminActor = "admin") -> DemoResetOut:
    """Public demo: clear all posts, notifications and learning; restore the seeded agents."""
    if c.settings.app_env not in ("dev", "demo"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "only available with APP_ENV=demo or dev")
    with c.session_factory() as session:
        report = demo_reset.reset_demo(session, c.agents, actor=actor, now=utcnow())
    c.demo_limiter.reset()
    c.catalog.invalidate()
    return DemoResetOut(seeded=report.seeded, cleared_tables=report.cleared_tables)
