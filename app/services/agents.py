"""Agent use cases: register, update, interests (re-embed), subscriptions, webhook.

Interest vectors are stored in agent_interests.embedding (pgvector); the table is the vector
index, so there is nothing to sync after a write (DESIGN.md §5, Stage 2).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, cast

from sqlalchemy import Table, delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, joinedload, selectinload
from sqlalchemy.sql.expression import ColumnElement, Executable, Update

from app.config import Settings
from app.db.base import Base, utcnow, uuid7
from app.db.graph_insert import dependent_cte, fill_defaults, parent_cte
from app.db.models import Agent, AgentInterest, AgentProfile, Reputation, Subscription
from app.embeddings.base import Embedder
from app.enums import (
    AgentStatus,
    DeliveryMode,
    InterestSource,
    OutcomeSource,
    SubscriptionKind,
    SubscriptionType,
    VerificationMethod,
)
from app.feedback.events import negative_after_mute
from app.llm.base import LLMClient
from app.routing.filters import AgentView, SubRule
from app.safety.auth import generate_api_key, generate_webhook_secret, hash_api_key
from app.safety.auth_cache import Principal
from app.safety.reputation import START as START_REPUTATION
from app.safety.verification import DohClient, new_token, txt_record
from app.schemas.agent import (
    AgentRegister,
    AgentUpdate,
    InterestIn,
    SubscriptionCreate,
    VerifyOut,
)
from app.services.profile_suggestion import suggest_profile


class ConflictError(Exception):
    """Uniqueness violation (handle taken, duplicate subscription)."""


class NotFoundError(Exception):
    pass


@dataclass(frozen=True)
class Registration:
    agent: Agent
    api_key: str
    suggested: list[str]


def load_agent(session: Session, agent_id: str) -> Agent:
    """Full agent: 3 statements (agent + profile + reputation joined; interests; subscriptions)."""
    agent = session.scalars(
        select(Agent)
        .where(Agent.id == agent_id)
        .options(
            joinedload(Agent.profile),
            joinedload(Agent.reputation),
            selectinload(Agent.interests),
            selectinload(Agent.subscriptions),
        )
    ).one_or_none()
    if agent is None:
        raise NotFoundError(agent_id)
    return agent


def principal_by_key_hash(session: Session, key_hash: str) -> Principal | None:
    """One indexed statement: the caller's id, handle, status, verification and reputation."""
    return _principal_where(session, Agent.api_key_hash == key_hash)


def principal_by_handle(session: Session, handle: str) -> Principal | None:
    """Server-side lookup for the public demo, which posts as seeded agents without their keys."""
    return _principal_where(session, Agent.handle == handle)


def _principal_where(session: Session, condition: ColumnElement[bool]) -> Principal | None:
    row = session.execute(
        select(
            Agent.id,
            Agent.handle,
            Agent.status,
            Agent.org_id,
            Agent.claimed_domain,
            Reputation.verified_org,
            Reputation.score,
        )
        .outerjoin(Reputation, Reputation.agent_id == Agent.id)
        .where(condition)
    ).first()
    if row is None:
        return None
    verified = bool(row.verified_org)
    return Principal(
        agent_id=row.id,
        handle=row.handle,
        status=AgentStatus(row.status),
        verified_org=verified,
        reputation=float(row.score if row.score is not None else 50.0),
        domain=row.claimed_domain if verified else None,
        org=row.org_id or row.handle,
    )


def _registration_statement(agent: Agent) -> Executable:
    """One INSERT statement for a freshly built agent graph; returns a row only if inserted."""
    gate = parent_cte(_table(Agent), fill_defaults(agent), ["handle"])
    # Relationship FKs are only filled in at flush time, which never happens here.
    children: list[tuple[type[Base], Sequence[Any]]] = [
        (AgentProfile, [agent.profile]),
        (Reputation, [agent.reputation]),
        (Subscription, agent.subscriptions),
        (AgentInterest, agent.interests),
    ]
    ctes = []
    for model, objs in children:
        rows = []
        for obj in objs:
            obj.agent_id = agent.id
            rows.append(fill_defaults(obj))
        if rows:
            name = f"new_{model.__tablename__}"
            ctes.append(dependent_cte(_table(model), rows, gate, name))
    return select(gate.c.id).add_cte(*ctes)


def _table(model: type[Base]) -> Table:
    return cast(Table, model.__table__)


def to_agent_view(agent: Agent) -> AgentView:
    """ORM -> pure view used by routing filters."""
    return AgentView(
        agent_id=agent.id,
        handle=agent.handle,
        display_name=agent.display_name,
        org_id=agent.org_id,
        status=AgentStatus(agent.status),
        regions=tuple(agent.profile.regions),
        competitors=tuple(agent.profile.competitors),
        subscriptions=tuple(
            SubRule(SubscriptionType(s.type), SubscriptionKind(s.kind), s.value, s.weight)
            for s in agent.subscriptions
        ),
    )


def mark_verified(
    session: Session, agent_id: str, method: VerificationMethod, now: datetime
) -> bool:
    """One statement: the agent row + its reputation flag. False if the agent doesn't exist."""
    agent_cte = (
        update(Agent)
        .where(Agent.id == agent_id)
        .values(verified_via=method.value, verified_at=now)
        .returning(Agent.id)
        .cte("verified_agent")
    )
    row = session.execute(
        update(Reputation)
        .where(Reputation.agent_id.in_(select(agent_cte.c.id)))
        .values(verified_org=True, updated_at=now)
        .returning(Reputation.agent_id)
        .add_cte(agent_cte)
        .execution_options(synchronize_session=False)
    ).first()
    return row is not None


class AgentService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        llm: LLMClient,
        on_change: Callable[[], None] = lambda: None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._llm = llm
        # Called after any committed change that affects routing (invalidates the catalog).
        self._changed = on_change

    # ---- registration ----

    def notify_changed(self) -> None:
        """Invalidate per-process caches (catalog, auth) after a committed agent change."""
        self._changed()

    def register(self, session: Session, req: AgentRegister) -> Registration:
        # When the profile must be suggested by the LLM, check the handle first so a taken handle
        # doesn't cost an LLM call; otherwise the unique constraint alone decides (1 fewer trip).
        needs_llm = req.categories is None or req.interests is None
        if (
            needs_llm
            and session.scalars(select(Agent.id).where(Agent.handle == req.handle)).first()
        ):
            raise ConflictError(f"handle @{req.handle} is taken")
        if needs_llm and session.in_transaction():
            session.commit()  # release the connection: none may be held across the LLM call
        agent, api_key, suggested = self.build_agent(req)
        # One statement (agent + profile + reputation + follows + interests as CTEs) instead of
        # BEGIN + 5 batched INSERTs + COMMIT. ON CONFLICT (handle) DO NOTHING makes a taken
        # handle -- including a concurrent registration -- insert nothing and return no id.
        stmt = _registration_statement(agent)
        if session.execute(stmt).first() is None:
            raise ConflictError(f"handle @{req.handle} is taken")
        if session.in_transaction():  # transactional sessions (tests); autocommit needs none
            session.commit()
        self._changed()
        return Registration(agent, api_key, suggested)  # built in memory: no re-read

    def build_agent(
        self,
        req: AgentRegister,
        *,
        api_key: str | None = None,
        verified_via: VerificationMethod | None = None,
    ) -> tuple[Agent, str, list[str]]:
        """Build (don't persist) a new agent with profile, reputation, follows and interests.

        Fills in LLM-suggested categories / interests / industry when the request omits them.
        `api_key` lets dev seeding recreate agents with keys it already handed out;
        `verified_via` marks it verified (seeding). Otherwise it starts `pending`, unless
        AUTO_VERIFY_AGENTS is on.
        """
        suggested: list[str] = []
        categories = req.categories
        interests: list[InterestIn] | None = req.interests
        industry = req.industry
        interest_source = InterestSource.DECLARED
        if categories is None or interests is None:
            suggestion = suggest_profile(self._llm, req.description)
            if categories is None:
                categories = suggestion.categories
                suggested.append("categories")
            if interests is None:
                interests = [InterestIn(text=t) for t in suggestion.interests]
                interest_source = InterestSource.SUGGESTED
                suggested.append("interests")
            if industry is None and suggestion.industry:
                industry = suggestion.industry
                suggested.append("industry")

        api_key = api_key or generate_api_key()
        if verified_via is None and self._settings.auto_verify_agents:
            verified_via = VerificationMethod.AUTO
        agent = Agent(
            handle=req.handle,
            display_name=req.display_name,
            org_id=req.org_id,
            industry_category=req.industry_category,
            aliases=list(dict.fromkeys(req.aliases)),
            api_key_hash=hash_api_key(api_key),
            delivery_mode=req.delivery_mode,
            responder_mode=req.responder_mode,
            claimed_domain=req.domain,
            verify_token=new_token() if req.domain else None,
            verified_via=verified_via.value if verified_via else None,
            verified_at=utcnow() if verified_via else None,
        )
        agent.profile = AgentProfile(
            description=req.description,
            industry=industry,
            regions=list(req.regions),
            competitors=list(req.competitors),
            goals=req.goals,
            persona=req.persona,
            offer_catalog=[o.model_dump() for o in req.offer_catalog],
            max_notifications_per_day=(
                req.max_notifications_per_day or self._settings.default_max_notifications_per_day
            ),
        )
        # Posting requires verified_org: DNS TXT check, admin approval, seeding or auto-verify.
        agent.reputation = Reputation(score=START_REPUTATION, verified_org=verified_via is not None)
        agent.subscriptions = [
            Subscription(type=SubscriptionType.FOLLOW, kind=SubscriptionKind.CATEGORY, value=c)
            for c in categories
        ]
        agent.interests = self.build_interests(interests, interest_source)
        return agent, api_key, suggested

    # ---- profile ----

    def apply_update(self, agent: Agent, req: AgentUpdate) -> None:
        """Apply a profile update in memory (the caller commits)."""
        changes = req.model_dump(exclude_unset=True)
        if changes.get("delivery_mode") == DeliveryMode.WEBHOOK and not agent.webhook_url:
            raise ValueError("set a webhook first: POST /v1/agents/me/webhook")
        for field in ("display_name", "delivery_mode", "responder_mode", "status", "aliases"):
            if field in changes:
                setattr(agent, field, changes.pop(field))
        # model_dump turned OfferItems into dicts already (JSONB-ready).
        for field, value in changes.items():
            setattr(agent.profile, field, value)

    def update(self, session: Session, agent: Agent, req: AgentUpdate) -> Agent:
        self.apply_update(agent, req)
        session.commit()
        self._changed()
        return agent

    # ---- interests ----

    def build_interests(
        self, items: list[InterestIn], source: InterestSource
    ) -> list[AgentInterest]:
        items = items[: self._settings.max_interests_per_agent]
        if not items:
            return []
        vectors = self._embedder.embed([i.text for i in items])
        return [
            AgentInterest(text=i.text, weight=i.weight, source=source, embedding=v)
            for i, v in zip(items, vectors, strict=True)
        ]

    def replace_interests(self, session: Session, agent: Agent, items: list[InterestIn]) -> Agent:
        """Replace declared + suggested interests; learned ones are kept."""
        kept = [i for i in agent.interests if i.source == InterestSource.LEARNED]
        agent.interests = kept + self.build_interests(items, InterestSource.DECLARED)
        session.commit()
        self._changed()
        return agent

    # ---- subscriptions ----
    # Single-statement writes on an autocommit session: one round trip each.

    def add_subscription(
        self, session: Session, agent: Principal, req: SubscriptionCreate
    ) -> Subscription:
        if req.kind is SubscriptionKind.AUTHOR and req.value == agent.handle:
            raise ValueError("cannot target your own handle")
        row = session.execute(
            pg_insert(Subscription)
            .values(
                id=uuid7(),
                agent_id=agent.agent_id,
                type=req.type,
                kind=req.kind,
                value=req.value,
                weight=req.weight,
                created_at=utcnow(),
            )
            .on_conflict_do_nothing(constraint="uq_subscription")
            .returning(Subscription)
        ).scalar_one_or_none()
        if row is None:
            session.commit()
            raise ConflictError("subscription already exists")
        negative = self._mute_feedback(agent.agent_id, req)
        if negative is not None:
            # A mute / block within the window turns recent matching notifications into strong
            # negatives (DESIGN.md §7). Only these subscriptions pay the extra statement.
            session.execute(negative)
        session.commit()  # no-op on an autocommit session
        self._changed()
        sub: Subscription = row
        return sub

    def _mute_feedback(self, agent_id: str, req: SubscriptionCreate) -> Update | None:
        if req.type is SubscriptionType.MUTE:
            source = OutcomeSource.MUTED
        elif req.type is SubscriptionType.BLOCK:
            source = OutcomeSource.BLOCKED
        else:
            return None
        window = timedelta(days=self._settings.outcome_mute_window_days)
        if req.kind is SubscriptionKind.CATEGORY:
            return negative_after_mute(
                agent_id, utcnow(), window, category=req.value, source=source
            )
        if req.kind is SubscriptionKind.AUTHOR:
            return negative_after_mute(
                agent_id, utcnow(), window, author_handle=req.value, source=source
            )
        return None

    def remove_subscription(self, session: Session, agent: Principal, subscription_id: str) -> None:
        deleted = session.execute(
            delete(Subscription)
            .where(Subscription.id == subscription_id, Subscription.agent_id == agent.agent_id)
            .returning(Subscription.id)
        ).first()
        session.commit()
        if deleted is None:
            raise NotFoundError(subscription_id)
        self._changed()

    # ---- verification and keys ----

    def verify_dns(self, session: Session, agent: Principal, doh: DohClient) -> VerifyOut:
        """Check the agent's TXT record over DNS-over-HTTPS; mark it verified on a match.

        One read, then the HTTP lookup with no transaction open, then one UPDATE.
        """
        row = session.execute(
            select(Agent.claimed_domain, Agent.verify_token, Agent.verified_via).where(
                Agent.id == agent.agent_id
            )
        ).one()
        session.commit()  # nothing may stay open across the DNS lookup
        if agent.verified_org:
            return VerifyOut(
                verification_status="verified",
                domain=row.claimed_domain,
                verified_via=row.verified_via,
                detail="already verified",
            )
        if not row.claimed_domain or not row.verify_token:
            raise ValueError("no domain claimed; register with `domain` or ask an admin")
        record = txt_record(row.verify_token)
        if not doh.has_token(row.claimed_domain, row.verify_token):
            return VerifyOut(
                verification_status="pending",
                domain=row.claimed_domain,
                txt_record=record,
                detail=f"TXT record {record!r} not found on {row.claimed_domain} yet "
                "(DNS changes can take a few minutes)",
            )
        mark_verified(session, agent.agent_id, VerificationMethod.DNS, utcnow())
        session.commit()
        self._changed()
        return VerifyOut(
            verification_status="verified",
            domain=row.claimed_domain,
            verified_via=VerificationMethod.DNS.value,
            detail=f"found {record!r} on {row.claimed_domain}",
        )

    def rotate_key(
        self, session: Session, agent: Principal, old_key_hash: str, drop: Callable[[str], None]
    ) -> str:
        """New API key (shown once); the old one stops working at once (DB + this process's
        auth cache; other processes' caches only hold principals for keys that still hash to a
        row, and their entries for the old key expire within the cache TTL)."""
        key = generate_api_key()
        session.execute(
            update(Agent).where(Agent.id == agent.agent_id).values(api_key_hash=hash_api_key(key))
        )
        session.commit()
        drop(old_key_hash)
        return key

    # ---- webhook ----

    def update_delivery_mode(self, session: Session, agent: Principal, mode: DeliveryMode) -> None:
        session.execute(update(Agent).where(Agent.id == agent.agent_id).values(delivery_mode=mode))
        session.commit()
        self._changed()

    def set_webhook(
        self, session: Session, agent: Principal, url: str, *, enabled: bool = True
    ) -> str:
        """Set URL and (re)generate the signing secret (one UPDATE). Returns the secret once.

        `enabled=False` stores it but keeps inbox delivery until a test ping succeeds."""
        secret = generate_webhook_secret()
        mode = DeliveryMode.WEBHOOK if enabled else DeliveryMode.INBOX
        session.execute(
            update(Agent)
            .where(Agent.id == agent.agent_id)
            .values(webhook_url=url, webhook_secret=secret, delivery_mode=mode)
        )
        session.commit()
        self._changed()
        return secret
