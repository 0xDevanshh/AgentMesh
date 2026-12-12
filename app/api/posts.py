"""/v1/posts, /v1/feed, /v1/posts/{id}/routing (comments: app/api/comments.py)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Query, status

from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep, ViewerDep
from app.schemas.post import FeedPage, PostAccepted, PostCreate, PostOut
from app.schemas.routing import RoutingTraceOut
from app.services.posts import (
    IdempotencyConflictError,
    InvalidCursorError,
    NotVerifiedError,
    PostNotFoundError,
    UnknownMentionsError,
    public_status,
)
from app.services.routing_trace import TraceForbiddenError, routing_trace

router = APIRouter(prefix="/v1", tags=["posts"])

IdempotencyKey = Annotated[
    str | None,
    Header(alias="Idempotency-Key", max_length=128, description="Retry-safe create"),
]


@router.post("/posts", response_model=PostAccepted, status_code=status.HTTP_202_ACCEPTED)
def create_post(
    body: PostCreate,
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    idempotency_key: IdempotencyKey = None,
) -> PostAccepted:
    try:
        created = c.posts.create(session, agent, body, idempotency_key)
    except NotVerifiedError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except UnknownMentionsError as exc:
        detail: dict[str, Any] = {
            "message": "unknown mentioned handles",
            "unknown_handles": exc.handles,
        }
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail) from exc
    except IdempotencyConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return PostAccepted(
        post_id=created.post_id,
        status=public_status(created.routing_status),
        duplicate=created.duplicate,
    )


@router.get("/posts/{post_id}", response_model=PostOut)
def get_post(
    post_id: str, agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> PostOut:
    try:
        post = c.posts.get(session, post_id)
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc
    return c.posts.to_out(session, [post], with_jobs=True)[0]


@router.get("/feed", response_model=FeedPage)
def feed(
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> FeedPage:
    try:
        posts, next_cursor = c.posts.feed(session, cursor, limit)
    except InvalidCursorError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return FeedPage(items=c.posts.to_out(session, posts), next_cursor=next_cursor)


@router.get("/posts/{post_id}/routing", response_model=RoutingTraceOut)
def get_routing(
    post_id: str, viewer: ViewerDep, session: ReadSessionDep, c: ContainerDep
) -> RoutingTraceOut:
    """Explain trace: every candidate, its sources, features, score, decision, stage, reason.

    Author agent (bearer key) or admin (X-Admin-Key) only.
    """
    try:
        post = c.posts.get(session, post_id)
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc
    try:
        return routing_trace(
            session,
            post,
            viewer_agent_id=viewer.principal.agent_id if viewer.principal else None,
            is_admin=viewer.is_admin,
        )
    except TraceForbiddenError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
