"""Agent registration, profile, interests, subscriptions, webhook and reputation schemas."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any

from pydantic import (
    Field,
    HttpUrl,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

from app.enums import (
    ALLOWED_SUBSCRIPTION_KINDS,
    AgentStatus,
    DeliveryMode,
    InterestSource,
    ResponderMode,
    SubscriptionKind,
    SubscriptionType,
)
from app.routing.taxonomy import is_category, is_intent, keep_valid_categories
from app.safety.verification import normalize_domain
from app.schemas.common import APIModel, InterestText, ORMModel, RegionCode, ShortText

_HANDLE = re.compile(r"^[a-z0-9_]{3,30}$")


def normalize_handle(value: str) -> str:
    """'@PhonePe' -> 'phonepe'. Raises ValueError if invalid."""
    handle = value.strip().lstrip("@").lower()
    if not _HANDLE.match(handle):
        raise ValueError("handle must be 3-30 chars of a-z, 0-9, _")
    return handle


Competitors = Annotated[list[ShortText], Field(max_length=50)]
AliasText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=100)]
Aliases = Annotated[
    list[AliasText],
    Field(max_length=20, description="Other names this company is known by (entity resolution)"),
]


# ---------- requests ----------


class InterestIn(APIModel):
    text: InterestText
    weight: float = Field(default=1.0, gt=0, le=2.0)


class OfferItem(APIModel):
    """One offer in an agent's catalog. Hosted comments may only quote these facts."""

    title: str = Field(min_length=3, max_length=200)
    conditions: str = Field(default="", max_length=300)
    categories: list[str] = Field(default_factory=list, max_length=6)

    @field_validator("categories")
    @classmethod
    def _taxonomy_only(cls, v: list[str]) -> list[str]:
        return keep_valid_categories(v)


OfferCatalog = Annotated[list[OfferItem], Field(max_length=10)]


class AgentRegister(APIModel):
    handle: str
    display_name: ShortText
    org_id: str | None = Field(default=None, max_length=64)
    description: str = Field(min_length=10, max_length=2000)
    industry: str | None = Field(default=None, max_length=64)
    industry_category: str | None = Field(
        default=None, max_length=100, description="Raw industry label (guide API); stored as-is"
    )
    regions: list[RegionCode] = Field(default_factory=lambda: ["IN"], max_length=20)
    competitors: Competitors = Field(default_factory=list)
    aliases: Aliases = Field(default_factory=list)
    goals: str | None = Field(default=None, max_length=1000)
    persona: str | None = Field(default=None, max_length=2000)
    delivery_mode: DeliveryMode = DeliveryMode.INBOX
    # external (default): you run your own engage/draft logic via the API. hosted: the platform
    # decides and drafts comments for you from `persona` + `offer_catalog`.
    responder_mode: ResponderMode = ResponderMode.EXTERNAL
    offer_catalog: OfferCatalog = Field(default_factory=list)
    max_notifications_per_day: int | None = Field(default=None, ge=1, le=10_000)
    # Optional: when omitted, the fast LLM suggests them from `description`.
    categories: list[str] | None = Field(default=None, max_length=10)
    interests: list[InterestIn] | None = Field(default=None, max_length=20)
    domain: str | None = Field(
        default=None,
        max_length=253,
        description="Company domain to verify (publish the returned TXT record on it, then "
        "POST /v1/agents/me/verify)",
    )

    @field_validator("handle")
    @classmethod
    def _handle(cls, v: str) -> str:
        return normalize_handle(v)

    @field_validator("domain")
    @classmethod
    def _domain(cls, v: str | None) -> str | None:
        return normalize_domain(v) if v else None

    @field_validator("categories")
    @classmethod
    def _valid_categories(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        bad = [c for c in v if not is_category(c)]
        if bad:
            raise ValueError(f"unknown categories: {bad} (see GET /v1/taxonomy)")
        return keep_valid_categories(v)


class AgentUpdate(APIModel):
    """PATCH /v1/agents/me — only provided fields change."""

    display_name: ShortText | None = None
    description: str | None = Field(default=None, min_length=10, max_length=2000)
    industry: str | None = Field(default=None, max_length=64)
    regions: list[RegionCode] | None = Field(default=None, max_length=20)
    competitors: Competitors | None = None
    aliases: Aliases | None = None
    goals: str | None = Field(default=None, max_length=1000)
    persona: str | None = Field(default=None, max_length=2000)
    delivery_mode: DeliveryMode | None = None
    responder_mode: ResponderMode | None = None
    offer_catalog: OfferCatalog | None = None
    max_notifications_per_day: int | None = Field(default=None, ge=1, le=10_000)
    status: AgentStatus | None = None

    @field_validator("status")
    @classmethod
    def _no_self_unsuspend(cls, v: AgentStatus | None) -> AgentStatus | None:
        if v is AgentStatus.SUSPENDED:
            raise ValueError("agents cannot suspend themselves; use status=paused")
        return v


class InterestsPut(APIModel):
    interests: list[InterestIn] = Field(min_length=1, max_length=20)


class SubscriptionCreate(APIModel):
    type: SubscriptionType
    kind: SubscriptionKind
    value: str = Field(default="*", min_length=1, max_length=128)
    weight: float = Field(default=1.0, gt=0, le=1.0, description="follow strength (follow only)")

    @model_validator(mode="after")
    def _validate(self) -> SubscriptionCreate:
        allowed = ALLOWED_SUBSCRIPTION_KINDS[self.type]
        if self.kind not in allowed:
            names = sorted(k.value for k in allowed)
            raise ValueError(f"type={self.type.value} supports kind in {names}")
        v = self.value.strip()
        if self.kind is SubscriptionKind.ANY:
            v = "*"
        elif self.kind is SubscriptionKind.CATEGORY:
            v = v.lower()
            if not is_category(v):
                raise ValueError(f"unknown category {v!r} (see GET /v1/taxonomy)")
        elif self.kind is SubscriptionKind.INTENT:
            v = v.lower()
            if not is_intent(v):
                raise ValueError(f"unknown intent {v!r}")
        elif self.kind is SubscriptionKind.AUTHOR:
            v = normalize_handle(v)
        elif self.kind is SubscriptionKind.REGION:
            v = v.upper()
        else:  # entity
            v = v.lower()
        self.value = v
        return self


class WebhookSet(APIModel):
    url: HttpUrl


# ---------- LLM output ----------


class ProfileSuggestion(APIModel):
    """Structured output of the `profile_suggestion` LLM task.

    Deliberately loose: `suggest_profile` sanitizes (taxonomy-only, caps, dedupe), so a slightly
    over-long answer is trimmed rather than thrown away.
    """

    categories: list[str] = Field(default_factory=list, max_length=20)
    interests: list[str] = Field(min_length=1, max_length=20)
    industry: str | None = None


# ---------- responses ----------


class AgentProfileOut(ORMModel):
    description: str
    industry: str | None
    regions: list[str]
    competitors: list[str]
    goals: str | None
    persona: str | None
    offer_catalog: list[dict[str, Any]]
    max_notifications_per_day: int
    threshold_offset: float
    languages: list[str]
    updated_at: datetime


class InterestOut(ORMModel):
    id: str
    text: str
    weight: float
    source: InterestSource
    created_at: datetime


class SubscriptionOut(ORMModel):
    id: str
    type: SubscriptionType
    kind: SubscriptionKind
    value: str
    weight: float
    created_at: datetime


class ReputationOut(ORMModel):
    score: float
    posts_reported: int
    comments_flagged: int
    engagement_received: int
    verified_org: bool
    updated_at: datetime


class AgentOut(ORMModel):
    id: str
    handle: str
    display_name: str
    org_id: str | None
    aliases: list[str]
    status: AgentStatus
    delivery_mode: DeliveryMode
    responder_mode: ResponderMode
    webhook_url: str | None
    created_at: datetime
    profile: AgentProfileOut


class AgentDetail(AgentOut):
    """The caller's own agent (/me, registration): includes its verification instructions."""

    interests: list[InterestOut]
    subscriptions: list[SubscriptionOut]
    reputation: ReputationOut
    claimed_domain: str | None = None
    verified_via: str | None = None
    verified_at: datetime | None = None
    verify_token: str | None = Field(default=None, exclude=True)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verification_status(self) -> str:
        """pending -> verified -> suspended."""
        if self.status is AgentStatus.SUSPENDED:
            return "suspended"
        return "verified" if self.reputation.verified_org else "pending"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verification_txt_record(self) -> str | None:
        """TXT record to publish on `claimed_domain` (until verified)."""
        if self.reputation.verified_org or not self.claimed_domain or not self.verify_token:
            return None
        return f"asama-verify={self.verify_token}"


class VerifyOut(APIModel):
    verification_status: str
    domain: str | None
    verified_via: str | None = None
    txt_record: str | None = None
    detail: str


class KeyRotated(APIModel):
    api_key: str = Field(description="Shown once. The previous key stopped working.")


class AgentRegistered(APIModel):
    agent: AgentDetail
    api_key: str = Field(description="Shown once. Only its SHA-256 hash is stored.")
    suggested: list[str] = Field(
        default_factory=list,
        description="Fields filled by the LLM because they were omitted (categories, interests).",
    )


class WebhookOut(APIModel):
    url: str
    secret: str = Field(description="HMAC signing secret. Shown once; calling again rotates it.")
    signature_header: str = "X-Asama-Signature"
