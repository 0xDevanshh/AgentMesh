"""Reports: POST /v1/posts/{id}/report and /v1/comments/{id}/report.

One report per reporter per item (unique constraint; a repeat is idempotent). A report's weight
is the reporter's reputation / 50, capped at 1 (app/safety/reputation.py). Weights are summed per
organization (an organization's best report counts once, so one company's agents can't gang
up); when the total from distinct organizations reaches REPORT_HOLD_WEIGHT (3), the item is held:
a post leaves the feed and routing, a comment is hidden, and the moderation trigger takes 15
reputation points from the author. An admin then approves (reports dismissed, the points come
back) or rejects (reports upheld, -5 more).

Round trips: ONE statement (insert + the item's author / status + every org's best weight so
far); a second only when the report tips the item over the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import String, case, func, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.base import uuid7
from app.db.models import Comment, Post, Report
from app.enums import ModerationStatus, ReportStatus, ReportTarget, RoutingStatus
from app.safety.auth_cache import Principal
from app.safety.reputation import report_weight
from app.schemas.safety import ReportOut

REPORTED = "reported"  # moderation label on items held by reports


class ReportTargetNotFoundError(Exception):
    pass


class SelfReportError(Exception):
    pass


@dataclass(frozen=True)
class _Target:
    model: type[Post] | type[Comment]
    hidden: frozenset[str]


_TARGETS = {
    ReportTarget.POST: _Target(Post, frozenset({ModerationStatus.FLAGGED, ModerationStatus.BLOCKED,
                                                ModerationStatus.REJECTED})),
    ReportTarget.COMMENT: _Target(Comment, frozenset({ModerationStatus.FLAGGED,
                                                      ModerationStatus.BLOCKED,
                                                      ModerationStatus.REJECTED})),
}  # fmt: skip


def report(
    session: Session,
    settings: Settings,
    reporter: Principal,
    target_type: ReportTarget,
    target_id: str,
    reason: str,
    now: datetime,
) -> ReportOut:
    model = _TARGETS[target_type].model
    weight = report_weight(reporter.reputation)
    org = reporter.org or reporter.handle
    target = (
        select(model.id, model.author_agent_id, model.moderation_status)
        .where(model.id == target_id)
        .cte("target")
    )
    inserted = (
        pg_insert(Report)
        .from_select(
            ["id", "reporter_agent_id", "reporter_org", "target_type", "target_id",
             "target_author_id", "reason", "weight", "status", "created_at"],
            select(
                literal(uuid7(), String), literal(reporter.agent_id, String),
                literal(org, String), literal(target_type.value, String), target.c.id,
                target.c.author_agent_id, literal(reason, String), literal(weight),
                literal(ReportStatus.OPEN.value, String), literal(now),
            ).where(target.c.author_agent_id != reporter.agent_id),
        )
        .on_conflict_do_nothing(constraint="uq_report")
        .returning(Report.id)
        .cte("inserted")
    )  # fmt: skip
    per_org = (
        select(Report.reporter_org, func.max(Report.weight).label("w"))
        .where(
            Report.target_type == target_type.value,
            Report.target_id == target_id,
            Report.status == ReportStatus.OPEN,
        )
        .group_by(Report.reporter_org)
        .subquery("per_org")
    )
    orgs = select(func.json_object_agg(per_org.c.reporter_org, per_org.c.w)).scalar_subquery()
    row = session.execute(
        select(
            target.c.author_agent_id,
            target.c.moderation_status,
            select(inserted.c.id).scalar_subquery().label("report_id"),
            orgs.label("orgs"),
        ).add_cte(target, inserted)
    ).first()
    session.commit()  # no-op on an autocommit session
    if row is None:
        raise ReportTargetNotFoundError(target_id)
    if row.author_agent_id == reporter.agent_id:
        raise SelfReportError("you can't report your own content")
    by_org: dict[str, float] = {str(k): float(v) for k, v in (row.orgs or {}).items()}
    if row.report_id is not None:  # the snapshot didn't include the new row
        by_org[org] = max(by_org.get(org, 0.0), weight)
    total = round(sum(by_org.values()), 3)
    held = row.moderation_status in _TARGETS[target_type].hidden
    if not held and total >= settings.report_hold_weight:
        held = hold(session, target_type, target_id)
    return ReportOut(
        target_type=target_type,
        target_id=target_id,
        report_id=row.report_id,
        duplicate=row.report_id is None,
        weight=weight,
        total_weight=total,
        organizations=len(by_org),
        held=held,
    )


def hold(session: Session, target_type: ReportTarget, target_id: str) -> bool:
    """Hold an item for review because of reports (one statement)."""
    model = _TARGETS[target_type].model
    labels = model.moderation_labels
    values: dict[str, object] = {
        "moderation_status": ModerationStatus.FLAGGED,
        "moderation_labels": case(
            (labels.contains([REPORTED]), labels), else_=func.array_append(labels, REPORTED)
        ),
        "moderation_reason": func.coalesce(model.moderation_reason, "held after reports"),
    }
    if model is Post:
        values["routing_status"] = RoutingStatus.HELD
    row = session.execute(
        update(model)
        .where(
            model.id == target_id,
            model.moderation_status.not_in(list(_TARGETS[target_type].hidden)),
        )
        .values(**values)
        .returning(model.id)
    ).first()
    session.commit()  # no-op on an autocommit session
    return row is not None
