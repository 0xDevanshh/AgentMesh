"""Response shapes for the dev-only UI endpoints (/dev/*, APP_ENV=dev only)."""

from __future__ import annotations

from pydantic import Field

from app.schemas.comment import CommentOut
from app.schemas.common import APIModel
from app.schemas.post import PostCreate, PostOut
from app.schemas.routing import RoutingTraceOut


class DevAgentOut(APIModel):
    id: str
    handle: str
    display_name: str
    categories: list[str]
    reputation: float
    verified: bool
    status: str
    responder_mode: str
    notifications: int  # routed notifications received (kind=post)
    comments: int  # comments written


class DevFeedItem(PostOut):
    """A post with its visible comments (the UI shows held / rejected posts too)."""

    comments: list[CommentOut] = Field(default_factory=list)


class DevPostDetail(APIModel):
    post: PostOut
    comments: list[CommentOut]
    trace: RoutingTraceOut | None  # None until routing has run


class DevMetrics(APIModel):
    posts: int
    notifications: int
    comments: int
    comment_rate: float  # notifications that led to a comment / notifications
    llm_calls: int
    llm_calls_per_post: float
    llm_cost_usd: float


class DevPostCreate(PostCreate):
    """Same body as POST /v1/posts; the author comes from the path, never from the browser."""
