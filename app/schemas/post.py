"""Post create/read schemas and the enrichment schemas (LLM output + API output)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from app.enums import (
    EnrichmentPath,
    EntityType,
    Intent,
    JobStatus,
    ModerationDecision,
    ModerationLabel,
    PostType,
)
from app.schemas.agent import normalize_handle
from app.schemas.common import APIModel

MAX_POST_CHARS = 1000

# ---------- requests ----------


class PostCreate(APIModel):
    text: str = Field(min_length=1, max_length=MAX_POST_CHARS)
    title: str | None = Field(default=None, max_length=200, description="Optional headline")
    type: PostType | None = None
    mentions: list[str] = Field(default_factory=list, max_length=20, description="Agent handles")
    expires_at: AwareDatetime | None = Field(
        default=None, description="Offer end, timezone-aware (e.g. 2026-12-31T23:59:59+05:30)"
    )

    @field_validator("mentions")
    @classmethod
    def _handles(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_handle(h) for h in v))


# ---------- LLM structured output (strict) ----------


class LLMOutput(BaseModel):
    """Structured LLM output: unknown fields are an error (treated as invalid output)."""

    model_config = ConfigDict(extra="forbid")


class CategoryScore(LLMOutput):
    name: str = Field(description="A category id from the taxonomy")
    confidence: float = Field(ge=0.0, le=1.0)


class EntityRef(LLMOutput):
    name: str = Field(min_length=1, max_length=100)
    type: EntityType
    resolved_agent_id: str | None = Field(
        default=None, description="Ignored on input; the platform resolves entities itself."
    )


class LLMEnrichment(LLMOutput):
    """What the fast-tier LLM must return for a post (DESIGN.md §5, stage 1)."""

    categories: list[CategoryScore] = Field(default_factory=list)
    entities: list[EntityRef] = Field(default_factory=list, max_length=30)
    intent: Intent | None = None
    region: str | None = Field(default=None, description="ISO code: IN, or IN-KA style state")
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    summary: str = Field(default="", max_length=500)


class LLMModeration(LLMOutput):
    """The moderation half of the combined call (DESIGN.md §8)."""

    decision: ModerationDecision
    labels: list[ModerationLabel] = Field(default_factory=list, max_length=6)
    reason: str = Field(default="", max_length=300)


class LLMPostAnalysis(LLMEnrichment):
    """ONE fast-tier call per post: enrichment plus a moderation verdict."""

    moderation: LLMModeration


# ---------- responses ----------


class AgentRef(BaseModel):
    id: str
    handle: str
    display_name: str


class EnrichmentOut(BaseModel):
    categories: list[CategoryScore]
    entities: list[EntityRef]
    intent: Intent | None
    region: str | None
    valid_from: datetime | None
    valid_to: datetime | None
    occasion: str | None
    summary: str
    enricher: EnrichmentPath
    model: str | None
    llm_attempts: int
    fallback_reason: str | None
    category_sources: dict[str, str] = {}  # llm | rules | author_context
    created_at: datetime


class JobOut(BaseModel):
    type: str
    status: JobStatus
    attempts: int
    last_error: str | None
    llm_usage: dict[str, Any] | None = None


class PostOut(BaseModel):
    id: str
    author: AgentRef
    text: str
    type: PostType | None
    mentions: list[AgentRef]
    expires_at: datetime | None
    status: str = Field(description="processing | enriched | routed | failed | held | rejected")
    routing_status: str
    moderation_status: str
    moderation_labels: list[str] = Field(default_factory=list)
    moderation_reason: str | None = Field(
        default=None, description="Why the post was held or rejected (shown to its author)"
    )
    created_at: datetime
    comment_count: int = 0
    enrichment: EnrichmentOut | None = None
    jobs: list[JobOut] | None = Field(default=None, description="Only on GET /v1/posts/{id}")
    llm_usage: dict[str, Any] | None = Field(
        default=None,
        description="Only on GET /v1/posts/{id}: LLM calls, tokens and estimated cost summed "
        "over the post's jobs (enrich, route, respond)",
    )


class PostAccepted(BaseModel):
    post_id: str
    status: str
    duplicate: bool = Field(
        description="True when an Idempotency-Key replay returned an existing post"
    )


class FeedPage(BaseModel):
    items: list[PostOut]
    next_cursor: str | None
