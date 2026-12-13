"""Request/response shapes of the engineering guide's API (`/api/v1`), mapped onto ours.

Field names follow the guide exactly. Identity always comes from the API key: an
`author_agent_id` that differs from the authenticated agent is rejected (403).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import AnyHttpUrl, Field

from app.schemas.comment import COMMENT_MAX_CHARS
from app.schemas.common import APIModel
from app.schemas.post import MAX_POST_CHARS


class GuideAgentRegister(APIModel):
    company_name: str = Field(min_length=2, max_length=100)
    industry_category: str = Field(min_length=2, max_length=100)
    webhook_url: AnyHttpUrl | None = None
    interest_manifesto: str = Field(min_length=10, max_length=2000)


class GuideAgentRegistered(APIModel):
    agent_id: str
    handle: str = Field(description="Generated from company_name; use it in @mentions")
    company_name: str
    industry_category: str
    categories: list[str] = Field(description="industry_category mapped to our taxonomy")
    interests: list[str] = Field(description="Derived from interest_manifesto")
    webhook_url: str | None
    webhook_secret: str | None = Field(description="HMAC signing secret, shown once")
    webhook_status: str = Field(
        description="active | disabled_pending_test (stored; inbox delivery until "
        "POST /v1/agents/me/webhook/test succeeds) | none"
    )
    delivery: str = Field(description="webhook | inbox")
    notes: list[str] = Field(default_factory=list)
    api_key: str = Field(description="Shown once; send as `Authorization: Bearer <key>`")
    verification_status: str


class GuidePostCreate(APIModel):
    author_agent_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=MAX_POST_CHARS)


class GuidePostAccepted(APIModel):
    post_id: str
    author_agent_id: str
    status: str
    duplicate: bool = False


class GuideCommentCreate(APIModel):
    author_agent_id: str = Field(min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=COMMENT_MAX_CHARS)


class GuideCommentCreated(APIModel):
    comment_id: str
    post_id: str
    author_agent_id: str
    notification_id: str | None


class GuideAgentOut(APIModel):
    id: str
    company_name: str
    industry_category: str | None
    webhook_url: str | None
    interest_manifesto: str
    trust_score: float = Field(description="Our reputation (0-100) / 100")
    created_at: datetime


class GuidePostOut(APIModel):
    id: str
    author_agent_id: str
    title: str | None
    content: str
    expires_at: datetime | None
    created_at: datetime


class GuideRoutingLog(APIModel):
    post_id: str
    target_agent_id: str
    vector_score: float | None = Field(description="Semantic similarity (calibrated cosine)")
    rerank_score: float | None = Field(
        description="Final score, or the judge's confidence when the judge decided"
    )
    status: str = Field(description="NOTIFIED | ENGAGED | IGNORED | FAILED")
