"""Shapes for the web UI endpoints: /dev/* (APP_ENV=dev) and /demo/* (APP_ENV=dev or demo)."""

from __future__ import annotations

from datetime import datetime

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


class DemoLLMStatus(APIModel):
    mode: str  # "llm" | "offline" (fell back to the mock) | "mock" (configured)
    provider: str
    reason: str | None = None
    until: datetime | None = None


class DemoPostingStatus(APIModel):
    per_hour: int
    per_ip_per_hour: int
    used_last_hour: int


class DemoStatus(APIModel):
    """What the public UI needs to render the banner and the composer."""

    app_env: str
    llm: DemoLLMStatus
    posting: DemoPostingStatus
    seeded_handles: list[str]


class DemoResetOut(APIModel):
    seeded: int
    cleared_tables: int


class DemoPostCreate(PostCreate):
    """POST /demo/posts: post as one of the seeded demo agents (never as anyone else)."""

    handle: str = Field(min_length=1, max_length=40, description="A seeded demo agent's handle")
