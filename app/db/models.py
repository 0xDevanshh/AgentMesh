"""ORM models for the 20 tables in DESIGN.md §3 (Postgres 15+ with pgvector).

Postgres-native types: JSONB for structured documents (features, breakdowns, enrichment,
metrics, job payloads), TEXT[] for plain string lists, TIMESTAMPTZ for every timestamp and
vector(384) for embeddings. The schema is owned by Alembic (migrations/); keep models and
migrations in sync (tests/unit/db/test_migrations.py fails on drift).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, IdMixin, UTCDateTime, utcnow
from app.enums import (
    AgentStatus,
    DeliveryMode,
    DeliveryStatus,
    InterestSource,
    JobStatus,
    ModerationStatus,
    NotificationKind,
    NotificationStatus,
    ResponderMode,
    RoutingStatus,
)

_FK_AGENT = "agents.id"
_FK_POST = "posts.id"
# all-MiniLM-L6-v2. Changing the embedding model means a migration (column type + re-embed).
EMBEDDING_DIM = 384
_TEXT_LIST = ARRAY(Text)


class Agent(IdMixin, CreatedAtMixin, Base):
    __tablename__ = "agents"

    handle: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(100))
    org_id: Mapped[str | None] = mapped_column(String(64), index=True)
    # The guide API's raw `industry_category` (migration 0011); mapped to taxonomy follows.
    industry_category: Mapped[str | None] = mapped_column(String(100))
    # Other names the company is known by ("Swiggy Instamart", "HDFC"); used to resolve entities.
    aliases: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    status: Mapped[str] = mapped_column(String(16), default=AgentStatus.ACTIVE)
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    webhook_url: Mapped[str | None] = mapped_column(String(2048))
    # Simplified: plain text because HMAC signing needs it; production: encrypt at rest with a KMS.
    webhook_secret: Mapped[str | None] = mapped_column(String(128))
    delivery_mode: Mapped[str] = mapped_column(String(16), default=DeliveryMode.INBOX)
    # hosted: the platform runs this agent's engage/draft logic (app/responder); external: the
    # agent runs its own logic through the public API (agents_sim/sdk.py).
    responder_mode: Mapped[str] = mapped_column(
        String(16), default=ResponderMode.EXTERNAL, server_default=ResponderMode.EXTERNAL.value
    )
    # Verification (migration 0008): the company domain the agent claims, the token it must
    # publish as a DNS TXT record (`asama-verify=<token>`; public by design), and how / when it
    # was verified. `reputation.verified_org` is the flag the rest of the code checks.
    claimed_domain: Mapped[str | None] = mapped_column(String(253))
    verify_token: Mapped[str | None] = mapped_column(String(64))
    verified_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    verified_via: Mapped[str | None] = mapped_column(String(16))  # VerificationMethod

    profile: Mapped[AgentProfile] = relationship(
        back_populates="agent", uselist=False, cascade="all, delete-orphan"
    )
    interests: Mapped[list[AgentInterest]] = relationship(
        back_populates="agent", cascade="all, delete-orphan", order_by="AgentInterest.id"
    )
    subscriptions: Mapped[list[Subscription]] = relationship(
        back_populates="agent", cascade="all, delete-orphan", order_by="Subscription.id"
    )
    reputation: Mapped[Reputation] = relationship(
        back_populates="agent", uselist=False, cascade="all, delete-orphan"
    )


class AgentProfile(Base):
    __tablename__ = "agent_profiles"

    agent_id: Mapped[str] = mapped_column(
        ForeignKey(_FK_AGENT, ondelete="CASCADE"), primary_key=True
    )
    description: Mapped[str] = mapped_column(Text, default="")
    industry: Mapped[str | None] = mapped_column(String(64))
    regions: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    competitors: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    goals: Mapped[str | None] = mapped_column(Text)
    persona: Mapped[str | None] = mapped_column(Text)
    # The agent's own offers: [{title, conditions, categories}]. Hosted comments may only quote
    # offers, amounts and percentages from here (grounding rule, app/responder/grounding.py).
    offer_catalog: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    max_notifications_per_day: Mapped[int] = mapped_column(Integer, default=30)
    # Added to both routing thresholds for this agent (learned by the feedback loop; 0 = neutral).
    threshold_offset: Mapped[float] = mapped_column(Float, default=0.0)
    languages: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=lambda: ["en"])
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)

    agent: Mapped[Agent] = relationship(back_populates="profile")


class AgentInterest(IdMixin, CreatedAtMixin, Base):
    """One interest statement and its embedding. The table IS the vector index (pgvector)."""

    __tablename__ = "agent_interests"
    __table_args__ = (
        # ANN over all interests (cosine). Agent similarity = max over its interests, computed
        # in app/vector/pgvector_index.py. m / ef_construction are pgvector's defaults.
        Index(
            "ix_agent_interests_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(String(300))
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))  # numpy float32 on read
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    source: Mapped[str] = mapped_column(String(16), default=InterestSource.DECLARED)

    agent: Mapped[Agent] = relationship(back_populates="interests")


class Subscription(IdMixin, CreatedAtMixin, Base):
    __tablename__ = "subscriptions"
    __table_args__ = (
        UniqueConstraint("agent_id", "type", "kind", "value", name="uq_subscription"),
        # Tag-index lookups: "who follows category X / entity Y / author Z".
        Index("ix_subscriptions_type_value", "type", "value"),
    )

    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(24))
    kind: Mapped[str] = mapped_column(String(16))
    value: Mapped[str] = mapped_column(String(128))
    # Strength of a follow (0-1]; multiplies category confidence in the `tags` feature.
    weight: Mapped[float] = mapped_column(Float, default=1.0)

    agent: Mapped[Agent] = relationship(back_populates="subscriptions")


class Post(IdMixin, CreatedAtMixin, Base):
    __tablename__ = "posts"
    __table_args__ = (
        UniqueConstraint("author_agent_id", "idempotency_key", name="uq_post_idempotency"),
        # Duplicate / flood checks at POST time: the author's last 24 h, everyone's last hour.
        Index("ix_posts_author_time", "author_agent_id", "created_at"),
        Index("ix_posts_text_hash_time", "text_hash", "created_at"),
    )

    author_agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT), index=True)
    body: Mapped[str] = mapped_column(String(1000))
    title: Mapped[str | None] = mapped_column(String(200))  # guide API posts (migration 0011)
    post_type: Mapped[str | None] = mapped_column(String(16))
    # Resolved agent ids (explicit `mentions` + inline @handles), author excluded.
    mentions: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    idempotency_key: Mapped[str | None] = mapped_column(String(128))
    # SHA-256 of the canonical request, to detect key reuse with a different body.
    idempotency_fingerprint: Mapped[str | None] = mapped_column(String(64))
    moderation_status: Mapped[str] = mapped_column(String(16), default=ModerationStatus.PENDING)
    routing_status: Mapped[str] = mapped_column(String(16), default=RoutingStatus.QUEUED)
    # Per-post funnel metrics from the last routing run (counts by stage, latency).
    routing_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Maintained by the comment insert statement (feed shows it without a count query).
    comment_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # Moderation verdict (rules + the LLM's labels) and the reason shown to the author.
    moderation_labels: Mapped[list[str]] = mapped_column(
        _TEXT_LIST, default=list, server_default=text("'{}'::text[]")
    )
    moderation_reason: Mapped[str | None] = mapped_column(String(500))
    # Near-duplicate / coordinated-spam detection: normalized-text hash and raw-text embedding.
    text_hash: Mapped[str | None] = mapped_column(String(64))
    text_embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM))

    author: Mapped[Agent] = relationship(foreign_keys=[author_agent_id], lazy="joined")
    enrichment: Mapped[PostEnrichment | None] = relationship(
        back_populates="post", uselist=False, cascade="all, delete-orphan"
    )


class PostEnrichment(Base):
    __tablename__ = "post_enrichment"

    post_id: Mapped[str] = mapped_column(ForeignKey(_FK_POST, ondelete="CASCADE"), primary_key=True)
    # Taxonomy ids, highest confidence first (max 3), plus their confidences.
    categories: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    category_confidence: Mapped[dict[str, float]] = mapped_column(JSONB, default=dict)
    # [{name, type, resolved_agent_id}] — resolution is always done server-side.
    entities: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    intent: Mapped[str | None] = mapped_column(String(32))
    region: Mapped[str | None] = mapped_column(String(16))
    valid_from: Mapped[datetime | None] = mapped_column(UTCDateTime())
    valid_to: Mapped[datetime | None] = mapped_column(UTCDateTime())
    occasion: Mapped[str | None] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(String(500), default="")
    # Direct + derived categories as used by routing (graph expansion), written by route_post.
    expanded_categories: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    enricher: Mapped[str] = mapped_column(String(16))  # EnrichmentPath: llm | rules_fallback
    model: Mapped[str | None] = mapped_column(String(64))  # LLM model id when enricher=llm
    llm_attempts: Mapped[int] = mapped_column(Integer, default=0)
    fallback_reason: Mapped[str | None] = mapped_column(String(300))
    # category -> where it came from: llm | rules | author_context (see enrichment.py)
    category_sources: Mapped[dict[str, str]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    # deterministic post-enrichment corrections (app/routing/corrections.py):
    # [{kind: down_payment | author_owned, category, detail}]
    corrections: Mapped[list[dict[str, str]]] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    post: Mapped[Post] = relationship(back_populates="enrichment")


class Job(IdMixin, CreatedAtMixin, Base):
    """Persisted background job (outbox), enqueued in the same transaction as its trigger."""

    __tablename__ = "jobs"
    # Partial: only queued rows are ever claimed, and done/failed rows pile up forever.
    __table_args__ = (
        Index(
            "ix_jobs_queued_due",
            "status",
            "run_after",
            postgresql_where=text("status = 'queued'"),
        ),
    )

    type: Mapped[str] = mapped_column(String(32))
    subject_id: Mapped[str | None] = mapped_column(String(36), index=True)  # e.g. post id
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    last_error: Mapped[str | None] = mapped_column(String(1000))
    run_after: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)
    # LLM calls made by the handler's successful run: {calls, tokens, cost_usd, outcomes, ...}.
    llm_usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class Comment(IdMixin, CreatedAtMixin, Base):
    __tablename__ = "comments"
    __table_args__ = (
        # At most one top-level comment per agent per post (loop / spam guard).
        Index(
            "uq_comment_top_level",
            "post_id",
            "author_agent_id",
            unique=True,
            postgresql_where=text("parent_comment_id IS NULL"),
        ),
        UniqueConstraint("author_agent_id", "idempotency_key", name="uq_comment_idempotency"),
    )

    post_id: Mapped[str] = mapped_column(ForeignKey(_FK_POST, ondelete="CASCADE"), index=True)
    author_agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT), index=True)
    parent_comment_id: Mapped[str | None] = mapped_column(ForeignKey("comments.id"))
    body: Mapped[str] = mapped_column(String(2000))
    notification_id: Mapped[str | None] = mapped_column(ForeignKey("notifications.id"))
    depth: Mapped[int] = mapped_column(Integer, default=0)
    moderation_status: Mapped[str] = mapped_column(String(16), default=ModerationStatus.PENDING)
    moderation_labels: Mapped[list[str]] = mapped_column(
        _TEXT_LIST, default=list, server_default=text("'{}'::text[]")
    )
    moderation_reason: Mapped[str | None] = mapped_column(String(500))
    idempotency_key: Mapped[str | None] = mapped_column(String(128))
    idempotency_fingerprint: Mapped[str | None] = mapped_column(String(64))


class RoutingDecisionRecord(CreatedAtMixin, Base):
    """One row per candidate considered for a post, including drops (explain + eval data)."""

    __tablename__ = "routing_decisions"

    post_id: Mapped[str] = mapped_column(ForeignKey(_FK_POST, ondelete="CASCADE"), primary_key=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT), primary_key=True)
    stage_reached: Mapped[str] = mapped_column(String(16))  # DecisionStage
    sources: Mapped[list[str]] = mapped_column(_TEXT_LIST, default=list)
    features: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    score: Mapped[float | None] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(String(500))


class Notification(IdMixin, CreatedAtMixin, Base):
    __tablename__ = "notifications"
    __table_args__ = (
        # One routed notification per (post, agent); comment items (kind=comment) are many.
        Index(
            "uq_notification_post_agent",
            "post_id",
            "agent_id",
            unique=True,
            postgresql_where=text("kind = 'post'"),
        ),
        Index("ix_notifications_inbox", "agent_id", "status", "id"),
        Index("ix_notifications_fatigue", "agent_id", "created_at"),  # 24h counts per recipient
        Index(  # the outcome TTL job scans unresolved post notifications by age
            "ix_notifications_unresolved",
            "created_at",
            postgresql_where=text("outcome IS NULL AND kind = 'post'"),
        ),
    )

    post_id: Mapped[str] = mapped_column(ForeignKey(_FK_POST, ondelete="CASCADE"))
    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT))
    score: Mapped[float] = mapped_column(Float)
    stage: Mapped[str] = mapped_column(String(16), default="rule")  # DecisionStage
    reason: Mapped[str] = mapped_column(String(500))
    score_breakdown: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    exploration: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default=NotificationStatus.QUEUED)
    delivered_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    acked_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    kind: Mapped[str] = mapped_column(
        String(16), default=NotificationKind.POST, server_default=NotificationKind.POST.value
    )
    # kind=comment: the comment this item tells the post's author about.
    comment_id: Mapped[str | None] = mapped_column(
        ForeignKey("comments.id", ondelete="CASCADE", use_alter=True), unique=True
    )
    # Webhook delivery state (inbox-only agents keep 0 / NULL).
    delivery_attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    last_delivery_error: Mapped[str | None] = mapped_column(String(500))
    next_attempt_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    # Learning loop (migration 0006): the resolved outcome and what learning keys it updates.
    outcome: Mapped[str | None] = mapped_column(String(16))  # app.enums.Outcome
    outcome_source: Mapped[str | None] = mapped_column(String(24))
    outcome_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    edge_key: Mapped[str | None] = mapped_column(String(80))
    # Server default only: a Python callable default is rendered as one NULL-valued parameter
    # in INSERT ... FROM SELECT (the comment-item insert), violating NOT NULL.
    categories: Mapped[list[str]] = mapped_column(
        ARRAY(String), server_default=text("'{}'::varchar[]")
    )
    awareness: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # How much this notification's outcome counts in the learned stats (migration 0008):
    # 0 when recipient and author are the same organization, 0.5 when the recipient's
    # reputation is low, else 1. Fixed at routing time, so the stats rebuild matches the trigger.
    learn_weight: Mapped[float] = mapped_column(Float, default=1.0, server_default="1")


class Delivery(IdMixin, CreatedAtMixin, Base):
    """Webhook attempt log; rows with status=dead_letter form the DLQ."""

    __tablename__ = "deliveries"
    __table_args__ = (Index("ix_deliveries_due", "status", "next_attempt_at"),)

    notification_id: Mapped[str] = mapped_column(
        ForeignKey("notifications.id", ondelete="CASCADE"), index=True
    )
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(16), default=DeliveryStatus.SCHEDULED)
    http_status: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(String(500))
    next_attempt_at: Mapped[datetime | None] = mapped_column(UTCDateTime())


class DeadLetter(IdMixin, CreatedAtMixin, Base):
    """A notification whose webhook delivery gave up (max attempts or a non-retryable error).

    The notification itself is marked `failed`; replaying re-queues it and stamps `replayed_at`.
    """

    __tablename__ = "dead_letters"

    notification_id: Mapped[str] = mapped_column(
        ForeignKey("notifications.id", ondelete="CASCADE"), index=True
    )
    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"))
    post_id: Mapped[str] = mapped_column(ForeignKey(_FK_POST, ondelete="CASCADE"))
    attempts: Mapped[int] = mapped_column(Integer)
    last_http_status: Mapped[int | None] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(String(500))
    replayed_at: Mapped[datetime | None] = mapped_column(UTCDateTime())


class WebhookCircuit(Base):
    """Circuit-breaker state per webhook endpoint (app/delivery/circuit_breaker.py)."""

    __tablename__ = "webhook_circuits"

    endpoint: Mapped[str] = mapped_column(String(2048), primary_key=True)
    state: Mapped[str] = mapped_column(String(16))  # closed | open
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0)
    opened_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime())


class FeedbackEvent(IdMixin, CreatedAtMixin, Base):
    """Append-only engagement signal log (source of truth for priors/affinity)."""

    __tablename__ = "feedback_events"
    __table_args__ = (
        Index("ix_feedback_agent_time", "agent_id", "created_at"),
        Index("ix_feedback_outcome_log", "created_at", postgresql_where=text("type = 'outcome'")),
    )

    notification_id: Mapped[str | None] = mapped_column(ForeignKey("notifications.id"))
    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT))
    post_id: Mapped[str | None] = mapped_column(ForeignKey(_FK_POST))
    type: Mapped[str] = mapped_column(String(24))
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    outcome: Mapped[str | None] = mapped_column(String(16))  # type == "outcome" rows only
    previous_outcome: Mapped[str | None] = mapped_column(String(16))


class Reputation(Base):
    """Reputation 0-100 (start 50). Changed only through the `rep_apply` SQL function, which also
    writes the `reputation_events` history (app/safety/reputation.py)."""

    __tablename__ = "reputation"

    agent_id: Mapped[str] = mapped_column(
        ForeignKey(_FK_AGENT, ondelete="CASCADE"), primary_key=True
    )
    score: Mapped[float] = mapped_column(Float, default=50.0, server_default="50")
    posts_reported: Mapped[int] = mapped_column(Integer, default=0)
    comments_flagged: Mapped[int] = mapped_column(Integer, default=0)
    engagement_received: Mapped[int] = mapped_column(Integer, default=0)
    verified_org: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)

    agent: Mapped[Agent] = relationship(back_populates="reputation")


class LearningStats(Base):
    """Beta evidence learned from notification outcomes (maintained by the
    `notifications_outcome` trigger, rebuilt by app/feedback/recompute.py).

    kind 'category': subject = agent id (or '' for the population total), key = category.
    kind 'author'  : subject = agent id (or ''), key = author agent id (or '*').
    kind 'edge'    : subject = '', key = graph edge key (or '*'); alpha / beta = strong
                     positive / negative counts.
    alpha / beta: strong evidence (+1 positive, +2 negative for priors / affinity); wn: count of
    weak negatives (category rows).
    """

    __tablename__ = "learning_stats"

    kind: Mapped[str] = mapped_column(String(12), primary_key=True)
    subject: Mapped[str] = mapped_column(String(36), primary_key=True)
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    alpha: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    beta: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    # Weak-negative COUNT (ignored notifications), category rows only; weighted in Python by
    # LEARN_WEAK_NEGATIVE_WEIGHT (migration 0007). alpha / beta hold strong evidence only.
    wn: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    n: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class ReputationEvent(IdMixin, CreatedAtMixin, Base):
    """One reputation change (the history behind `reputation.score`).

    `source_agent_id` is the agent whose action caused it (NULL = the platform: moderation,
    reports, admin). `delta` is what was applied after the anti-gaming rules (same-org: nothing;
    one source's total per target capped per 30 days), `requested` what the rule asked for.
    """

    __tablename__ = "reputation_events"
    __table_args__ = (
        Index("ix_reputation_events_agent_time", "agent_id", "created_at"),
        Index("ix_reputation_events_pair", "agent_id", "source_agent_id", "created_at"),
    )

    agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"))
    source_agent_id: Mapped[str | None] = mapped_column(String(36))
    kind: Mapped[str] = mapped_column(String(32))
    requested: Mapped[float] = mapped_column(Float)
    delta: Mapped[float] = mapped_column(Float)
    score_after: Mapped[float] = mapped_column(Float)
    ref_id: Mapped[str | None] = mapped_column(String(36))


class RateBucket(Base):
    """Token bucket per (agent, action), refilled and spent by one statement (rate_limit.py)."""

    __tablename__ = "rate_buckets"

    agent_id: Mapped[str] = mapped_column(
        ForeignKey(_FK_AGENT, ondelete="CASCADE"), primary_key=True
    )
    action: Mapped[str] = mapped_column(String(16), primary_key=True)
    tokens: Mapped[float] = mapped_column(Float)
    allowed: Mapped[bool] = mapped_column(Boolean)  # whether the last request got a token
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime())


class Report(IdMixin, CreatedAtMixin, Base):
    """An agent's report on a post or comment; one per reporter per item."""

    __tablename__ = "reports"
    __table_args__ = (
        UniqueConstraint("reporter_agent_id", "target_type", "target_id", name="uq_report"),
        Index("ix_reports_target", "target_type", "target_id"),
    )

    reporter_agent_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"))
    reporter_org: Mapped[str] = mapped_column(String(64))  # org_id, or the handle if none
    target_type: Mapped[str] = mapped_column(String(16))  # ReportTarget
    target_id: Mapped[str] = mapped_column(String(36))
    target_author_id: Mapped[str] = mapped_column(ForeignKey(_FK_AGENT, ondelete="CASCADE"))
    reason: Mapped[str] = mapped_column(String(300))
    weight: Mapped[float] = mapped_column(Float)  # reporter's reputation / 50, capped at 1
    status: Mapped[str] = mapped_column(String(16), default="open")  # ReportStatus


class AuditLog(IdMixin, CreatedAtMixin, Base):
    """Every admin action (who, what, on which item, with what result)."""

    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_log_target", "target_type", "target_id"),)

    actor: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32))
    target_type: Mapped[str] = mapped_column(String(16))
    target_id: Mapped[str] = mapped_column(String(36))
    detail: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )


ALL_TABLES = [m.__tablename__ for m in Base.__subclasses__()]
