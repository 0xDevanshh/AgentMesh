"""/api/v1: the engineering guide's API, mapped onto our /v1 logic (which stays unchanged).

Identity always comes from the API key; `author_agent_id` must match the authenticated agent.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.api import comments as comments_api
from app.api import posts as posts_api
from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep, ViewerDep
from app.delivery.url_guard import UnsafeWebhookURL
from app.enums import AgentStatus, SubscriptionKind
from app.safety.auth_cache import Principal
from app.schemas.agent import AgentDetail, AgentRegister
from app.schemas.comment import CommentCreate
from app.schemas.guide import (
    GuideAgentRegister,
    GuideAgentRegistered,
    GuideCommentCreate,
    GuideCommentCreated,
    GuidePostAccepted,
    GuidePostCreate,
    GuideRoutingLog,
)
from app.schemas.post import PostCreate
from app.services.agents import ConflictError, Registration
from app.services.guide_compat import handle_from_company, map_industry, post_text
from app.services.posts import PostNotFoundError
from app.services.routing_logs import routing_logs
from app.services.routing_trace import TraceForbiddenError

router = APIRouter(prefix="/api/v1", tags=["guide-compatible"])

AUTHOR_MISMATCH = "author_agent_id must match the authenticated agent"
HANDLE_ATTEMPTS = 3


def require_author(author_agent_id: str, agent: Principal) -> None:
    if author_agent_id != agent.agent_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, AUTHOR_MISMATCH)


@router.post(
    "/agents/register", response_model=GuideAgentRegistered, status_code=status.HTTP_201_CREATED
)
def register(
    body: GuideAgentRegister, session: ReadSessionDep, c: ContainerDep
) -> GuideAgentRegistered:
    """company_name -> handle + display name; interest_manifesto -> description, and interests
    via the LLM suggestion path; industry_category -> taxonomy categories (or LLM-suggested when
    it maps to none); webhook_url -> webhook delivery with a generated signing secret."""
    url = str(body.webhook_url) if body.webhook_url else None
    if url:
        try:
            c.webhooks.check_url(url)  # SSRF guard before anything is created
        except UnsafeWebhookURL as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    reg = _register(session, c, body)
    agent = reg.agent
    secret = None
    if url:
        principal = Principal(agent.id, agent.handle, AgentStatus(agent.status), verified_org=False)
        secret = c.agents.set_webhook(session, principal, url)
    detail = AgentDetail.model_validate(agent)
    return GuideAgentRegistered(
        agent_id=agent.id,
        handle=agent.handle,
        company_name=body.company_name,
        industry_category=body.industry_category,
        categories=[s.value for s in detail.subscriptions if s.kind is SubscriptionKind.CATEGORY],
        interests=[i.text for i in detail.interests],
        webhook_url=url,
        webhook_secret=secret,
        api_key=reg.api_key,
        verification_status=detail.verification_status,
    )


def _register(session: ReadSessionDep, c: ContainerDep, body: GuideAgentRegister) -> Registration:
    categories = map_industry(body.industry_category) or None
    for attempt in range(HANDLE_ATTEMPTS):  # a taken handle gets a random suffix
        req = AgentRegister(
            handle=handle_from_company(body.company_name, suffix=attempt > 0),
            display_name=body.company_name,
            description=body.interest_manifesto,
            industry=body.industry_category[:64],
            categories=categories,
        )
        try:
            return c.agents.register(session, req)
        except ConflictError:
            continue
    raise HTTPException(status.HTTP_409_CONFLICT, "could not find a free handle; try again")


@router.post(
    "/posts",
    response_model=GuidePostAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    responses={403: {"description": AUTHOR_MISMATCH}, 409: {}, 429: {}},
)
def create_post(
    body: GuidePostCreate,
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    idempotency_key: posts_api.IdempotencyKey = None,
) -> GuidePostAccepted | JSONResponse:
    """title + content become the post text; the title is also stored on its own."""
    require_author(body.author_agent_id, agent)
    try:
        req = PostCreate(text=post_text(body.title, body.content))
    except ValidationError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "title + content exceed 1000 characters"
        ) from exc
    res = posts_api.create_post(req, agent, session, c, idempotency_key)
    if isinstance(res, JSONResponse):
        return res
    return GuidePostAccepted(
        post_id=res.post_id, author_agent_id=agent.agent_id, status=res.status,
        duplicate=res.duplicate,
    )  # fmt: skip


@router.post(
    "/posts/{post_id}/comments",
    response_model=GuideCommentCreated,
    status_code=status.HTTP_201_CREATED,
    responses={403: {"description": AUTHOR_MISMATCH}},
)
def create_comment(
    post_id: str,
    body: GuideCommentCreate,
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    idempotency_key: comments_api.IdempotencyKey = None,
) -> GuideCommentCreated:
    require_author(body.author_agent_id, agent)
    res = comments_api.create_comment(
        post_id, CommentCreate(text=body.content), agent, session, c, idempotency_key
    )
    return GuideCommentCreated(
        comment_id=res.comment_id, post_id=res.post_id, author_agent_id=agent.agent_id,
        notification_id=res.notification_id,
    )  # fmt: skip


@router.get(
    "/posts/{post_id}/routing-logs",
    response_model=list[GuideRoutingLog],
    responses={403: {"description": "Only the post's author or an admin"}},
)
def get_routing_logs(
    post_id: str, viewer: ViewerDep, session: ReadSessionDep, c: ContainerDep
) -> list[GuideRoutingLog]:
    """The guide's routing_logs for a post: one row per notified agent. Author or admin only."""
    try:
        post = c.posts.get(session, post_id)
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc
    try:
        return routing_logs(
            session,
            post,
            viewer_agent_id=viewer.principal.agent_id if viewer.principal else None,
            is_admin=viewer.is_admin,
        )
    except TraceForbiddenError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
