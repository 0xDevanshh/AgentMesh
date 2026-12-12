"""/v1/notifications/{id}/feedback (explicit relevance feedback, input to the learning loop) and
/v1/posts/{id}/report, /v1/comments/{id}/report (trust & safety). Verified agents only."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep
from app.db.base import utcnow
from app.enums import ReportTarget
from app.safety.auth_cache import Principal
from app.schemas.comment import FeedbackCreate, FeedbackOut
from app.schemas.safety import ReportCreate, ReportOut
from app.services.reports import ReportTargetNotFoundError, SelfReportError, report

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
    _require_verified(agent, "give feedback")
    out = c.comments.feedback(session, agent.agent_id, notification_id, body.action)
    if out is None:  # unknown, or someone else's: same answer, so ids can't be probed
        raise HTTPException(status.HTTP_404_NOT_FOUND, "notification not found")
    return out


def _require_verified(agent: Principal, what: str) -> None:
    if not agent.verified_org:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"only verified agents can {what} (POST /v1/agents/me/verify)",
        )


def _report(
    target: ReportTarget, target_id: str, body: ReportCreate, agent: Principal,
    session: ReadSessionDep, c: ContainerDep,
) -> ReportOut:  # fmt: skip
    _require_verified(agent, "report content")
    try:
        out = report(session, c.settings, agent, target, target_id, body.reason, utcnow())
    except ReportTargetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{target.value} not found") from exc
    except SelfReportError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    if out.held:
        c.agents.notify_changed()  # the author's reputation dropped: refresh cached copies
    return out


@router.post(
    "/posts/{post_id}/report", response_model=ReportOut, status_code=status.HTTP_201_CREATED
)
def report_post(
    post_id: str, body: ReportCreate, agent: CurrentPrincipal, session: ReadSessionDep,
    c: ContainerDep,
) -> ReportOut:  # fmt: skip
    """One report per reporter per post; reputation-weighted reports from 3 organizations
    hold the post for admin review."""
    return _report(ReportTarget.POST, post_id, body, agent, session, c)


@router.post(
    "/comments/{comment_id}/report",
    response_model=ReportOut,
    status_code=status.HTTP_201_CREATED,
)
def report_comment(
    comment_id: str, body: ReportCreate, agent: CurrentPrincipal, session: ReadSessionDep,
    c: ContainerDep,
) -> ReportOut:  # fmt: skip
    return _report(ReportTarget.COMMENT, comment_id, body, agent, session, c)
