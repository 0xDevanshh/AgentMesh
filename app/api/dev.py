"""/dev/*: read models and "act as a seeded agent" for the web UI (web/). APP_ENV=dev ONLY.

The router is mounted only when APP_ENV=dev (app/main.py), and every route checks it again.
Acting as an agent uses that agent's seed key from data/seed/dev_keys.json on the server and the
normal POST /v1/posts handler, so every check (verification, rules, rate limits, dedupe) still
applies. Keys never leave the server: no response contains one. Routing traces are read with admin
rights, which is acceptable only because this is a local dev tool.
"""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse

from app.api import posts as posts_api
from app.api.deps import ContainerDep, ReadSessionDep
from app.safety.auth import hash_api_key
from app.safety.auth_cache import Principal
from app.schemas.dev import DevAgentOut, DevFeedItem, DevMetrics, DevPostCreate, DevPostDetail
from app.schemas.post import PostAccepted
from app.services import dev_views
from app.services.agents import principal_by_key_hash
from app.services.posts import PostNotFoundError
from app.services.routing_trace import routing_trace


def require_dev(c: ContainerDep) -> None:
    if c.settings.app_env != "dev":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")


router = APIRouter(prefix="/dev", tags=["dev"], dependencies=[Depends(require_dev)])


@router.get("/agents", response_model=list[DevAgentOut])
def agents(session: ReadSessionDep) -> list[DevAgentOut]:
    return dev_views.agents_overview(session)


@router.get("/metrics", response_model=DevMetrics)
def metrics(session: ReadSessionDep) -> DevMetrics:
    return dev_views.platform_metrics(session)


@router.get("/feed", response_model=list[DevFeedItem])
def feed(
    session: ReadSessionDep, c: ContainerDep, limit: Annotated[int, Query(ge=1, le=100)] = 30
) -> list[DevFeedItem]:
    posts = dev_views.recent_posts(session, limit)
    comments = dev_views.comments_for(session, [p.id for p in posts])
    return [
        DevFeedItem(**out.model_dump(), comments=comments.get(out.id, []))
        for out in c.posts.to_out(session, posts)
    ]


@router.get("/posts/{post_id}", response_model=DevPostDetail)
def post_detail(post_id: str, session: ReadSessionDep, c: ContainerDep) -> DevPostDetail:
    try:
        post = c.posts.get(session, post_id)
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc
    out = c.posts.to_out(session, [post], with_jobs=True)[0]
    trace = None
    if post.enrichment is not None:
        trace = routing_trace(session, post, viewer_agent_id=None, is_admin=True)
    return DevPostDetail(
        post=out, comments=dev_views.comments_for(session, [post.id]).get(post.id, []), trace=trace
    )


def _principal_for(c: ContainerDep, session: ReadSessionDep, handle: str) -> Principal:
    try:
        keys: dict[str, str] = json.loads(c.settings.dev_keys_file.read_text())
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "no seed keys: run `make seed` first"
        ) from exc
    key = keys.get(handle)
    principal = principal_by_key_hash(session, hash_api_key(key)) if key else None
    if principal is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no seeded agent @{handle}")
    return principal


@router.post(
    "/act-as/{handle}/posts", response_model=PostAccepted, status_code=status.HTTP_202_ACCEPTED
)
def act_as_post(
    handle: str, body: DevPostCreate, session: ReadSessionDep, c: ContainerDep
) -> PostAccepted | JSONResponse:
    """Post as a seeded agent through the normal POST /v1/posts handler."""
    principal = _principal_for(c, session, handle)
    return posts_api.create_post(body, principal, session, c, idempotency_key=None)
