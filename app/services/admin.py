"""Admin moderation actions. Every action writes an `audit_log` row in the same statement.

- approve / reject a held post or comment. Approving a post that was never routed sets it
  `enriched` and enqueues route_post (same statement); one held after routing just reappears.
  Reports on the item become dismissed (approve) or upheld (reject); the moderation trigger
  gives the hold's reputation points back or takes 5 more.
- suspend / unsuspend an agent (unsuspend lifts reputation to at least REINSTATE_SCORE first, so
  the auto-suspension rule doesn't fire again at once).
- verify an agent (fallback for companies that can't publish a DNS TXT record).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Float, String, case, exists, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import CTE

from app.db.base import uuid7
from app.db.models import (
    Agent,
    AuditLog,
    Comment,
    Job,
    Post,
    Report,
    Reputation,
    ReputationEvent,
    RoutingDecisionRecord,
)
from app.enums import (
    AgentStatus,
    ModerationStatus,
    ReportStatus,
    ReportTarget,
    RoutingStatus,
    VerificationMethod,
)
from app.schemas.safety import (
    AdminActionOut,
    HeldItem,
    ReputationEventOut,
    ReputationHistory,
)
from app.services.agents import mark_verified
from app.workers.queue import SQLJobQueue
from app.workers.tasks import ROUTE_POST

REINSTATE_SCORE = 20.0


class TargetNotFoundError(Exception):
    pass


def _audit(actor: str, action: str, target_type: str, target_id: str, detail: dict[str, Any],
           now: datetime, source: CTE | None = None) -> CTE:  # fmt: skip
    """INSERT INTO audit_log (from `source` rows when given: only if the action matched)."""
    audit_id = uuid7()
    cols = select(
        literal(audit_id, String), literal(actor, String), literal(action, String),
        literal(target_type, String), literal(target_id, String), literal(detail, JSONB),
        literal(now),
    )  # fmt: skip
    if source is not None:
        cols = cols.select_from(source)
    return (
        insert(AuditLog)
        .from_select(
            ["id", "actor", "action", "target_type", "target_id", "detail", "created_at"], cols
        )
        .returning(AuditLog.id)
        .cte(f"audit_{action}")
    )


def decide(
    session: Session,
    queue: SQLJobQueue,
    target_type: ReportTarget,
    target_id: str,
    *,
    approve: bool,
    actor: str,
    note: str | None,
    now: datetime,
) -> AdminActionOut:
    """Approve or reject one held (flagged) post or comment. One statement."""
    model: type[Post] | type[Comment] = Post if target_type is ReportTarget.POST else Comment
    values: dict[str, Any] = {
        "moderation_status": ModerationStatus.APPROVED if approve else ModerationStatus.REJECTED
    }
    if model is Post:
        routed = exists().where(RoutingDecisionRecord.post_id == Post.id)
        values["routing_status"] = (
            case((routed, RoutingStatus.ROUTED.value), else_=RoutingStatus.ENRICHED.value)
            if approve
            else RoutingStatus.REJECTED
        )
    changed = (
        update(model)
        .where(model.id == target_id, model.moderation_status == ModerationStatus.FLAGGED)
        .values(**values)
        .returning(model.id, *([Post.routing_status] if model is Post else []))
        .cte("changed")
    )
    reports = (
        update(Report)
        .where(
            Report.target_type == target_type.value,
            Report.target_id.in_(select(changed.c.id)),
            Report.status == ReportStatus.OPEN,
        )
        .values(status=ReportStatus.DISMISSED if approve else ReportStatus.UPHELD)
        .returning(Report.id)
        .cte("reports")
    )
    action = "approve" if approve else "reject"
    audit = _audit(actor, action, target_type.value, target_id, {"note": note}, now, changed)
    ctes: list[CTE] = [changed, reports, audit]
    job_id: str | None = None
    if model is Post and approve:
        job = queue.new_job_row(ROUTE_POST, {"post_id": target_id}, subject_id=target_id)
        cols = list(job)
        job_cte = (
            insert(Job)
            .from_select(
                cols,
                select(*(literal(job[c], Job.__table__.c[c].type) for c in cols))
                .select_from(changed)
                .where(changed.c.routing_status == RoutingStatus.ENRICHED.value),
            )
            .returning(Job.id)
            .cte("route_job")
        )
        ctes.append(job_cte)
        job_select = select(job_cte.c.id).scalar_subquery()
    row = session.execute(
        select(
            select(audit.c.id).scalar_subquery().label("audit_id"),
            select(func.count()).select_from(reports).scalar_subquery().label("reports"),
            (job_select if model is Post and approve else literal(None)).label("job_id"),
        ).add_cte(*ctes)
    ).one()  # fmt: skip
    session.commit()  # no-op on an autocommit session
    if row.audit_id is None:
        raise TargetNotFoundError(f"no held {target_type.value} {target_id}")
    job_id = row.job_id
    if job_id:
        queue.notify()
    result = f"{'approved' if approve else 'rejected'}; {row.reports} report(s) " + (
        "dismissed" if approve else "upheld"
    )
    return AdminActionOut(
        action=action, target_type=target_type.value, target_id=target_id, result=result,
        audit_id=row.audit_id, job_id=job_id,
    )  # fmt: skip


def set_suspended(
    session: Session, agent_id: str, *, suspended: bool, actor: str, note: str | None,
    now: datetime,
) -> AdminActionOut:  # fmt: skip
    if not suspended:  # lift the score first, so rep_apply's auto-suspension can't re-fire
        session.execute(
            select(
                func.rep_apply(
                    Reputation.agent_id, None,
                    func.greatest(0, literal(REINSTATE_SCORE, Float) - Reputation.score),
                    "admin_reinstated", None, literal(now), type_=Float,
                )
            ).where(Reputation.agent_id == agent_id)
        )  # fmt: skip
    status = AgentStatus.SUSPENDED if suspended else AgentStatus.ACTIVE
    changed = (
        update(Agent).where(Agent.id == agent_id).values(status=status).returning(Agent.id)
        .cte("changed")
    )  # fmt: skip
    action = "suspend" if suspended else "unsuspend"
    audit = _audit(actor, action, "agent", agent_id, {"note": note}, now, changed)
    audit_id = session.execute(select(audit.c.id).add_cte(changed, audit)).scalar()
    session.commit()
    if audit_id is None:
        raise TargetNotFoundError(f"no agent {agent_id}")
    return AdminActionOut(action=action, target_type="agent", target_id=agent_id,
                          result=status.value, audit_id=audit_id)  # fmt: skip


def verify_agent(
    session: Session, agent_id: str, *, actor: str, note: str | None, now: datetime
) -> AdminActionOut:
    if not mark_verified(session, agent_id, VerificationMethod.ADMIN, now):
        session.commit()
        raise TargetNotFoundError(f"no agent {agent_id}")
    audit = _audit(actor, "verify", "agent", agent_id, {"note": note}, now)
    audit_id = session.execute(select(audit.c.id).add_cte(audit)).scalar_one()
    session.commit()
    return AdminActionOut(action="verify", target_type="agent", target_id=agent_id,
                          result="verified", audit_id=audit_id)  # fmt: skip


def held_items(session: Session, limit: int = 100) -> list[HeldItem]:
    """Flagged posts and comments, oldest first, with their open report counts."""
    out: list[HeldItem] = []
    for target, model in ((ReportTarget.POST, Post), (ReportTarget.COMMENT, Comment)):
        reports = (
            select(func.count())
            .where(
                Report.target_type == target.value,
                Report.target_id == model.id,
                Report.status == ReportStatus.OPEN,
            )
            .scalar_subquery()
        )
        rows = session.execute(
            select(model, Agent.handle, reports.label("reports"))
            .join(Agent, Agent.id == model.author_agent_id)
            .where(model.moderation_status == ModerationStatus.FLAGGED)
            .order_by(model.created_at)
            .limit(limit)
        ).all()
        out += [
            HeldItem(
                target_type=target,
                id=item.id,
                author_id=item.author_agent_id,
                author_handle=handle,
                text=item.body,
                moderation_status=item.moderation_status,
                moderation_labels=list(item.moderation_labels or ()),
                moderation_reason=item.moderation_reason,
                open_reports=n,
                created_at=item.created_at,
            )
            for item, handle, n in rows
        ]
    return out


def reputation_history(session: Session, agent_id: str, limit: int = 200) -> ReputationHistory:
    row = session.execute(
        select(Agent.handle, Agent.status, Reputation.score, Reputation.verified_org)
        .join(Reputation, Reputation.agent_id == Agent.id)
        .where(Agent.id == agent_id)
    ).first()
    if row is None:
        raise TargetNotFoundError(f"no agent {agent_id}")
    events = session.scalars(
        select(ReputationEvent)
        .where(ReputationEvent.agent_id == agent_id)
        .order_by(ReputationEvent.created_at.desc(), ReputationEvent.id.desc())
        .limit(limit)
    ).all()
    return ReputationHistory(
        agent_id=agent_id, handle=row.handle, status=row.status, verified=row.verified_org,
        score=row.score,
        events=[
            ReputationEventOut(
                kind=e.kind, source_agent_id=e.source_agent_id, requested=e.requested,
                delta=e.delta, score_after=e.score_after, ref_id=e.ref_id, created_at=e.created_at,
            )
            for e in events
        ],
    )  # fmt: skip
