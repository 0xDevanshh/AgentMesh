"""Load the routing AgentCatalog from the DB and cache it in memory.

One statement regardless of agent count, on an autocommit session (no BEGIN/ROLLBACK round
trips). The cache is invalidated by AgentService on
every agent / interest / subscription change in this process and also expires after
`catalog_ttl_seconds` (covers writes from other processes such as `make seed`).
Scale path (DESIGN.md §10): per-worker snapshot refreshed from a change stream.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Agent, AgentInterest, AgentProfile, Reputation, Subscription
from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.routing.catalog import AgentCatalog, CandidateProfile
from app.routing.filters import AgentView, SubRule


def load_catalog(session: Session) -> AgentCatalog:
    """Snapshot every agent (suspended ones too, so the filter log can say why they're out).

    ONE statement: each agent row carries its follows and interest texts as JSON arrays
    (correlated, indexed subqueries, ordered by id so the snapshot is deterministic).
    """
    subs = (
        select(
            func.coalesce(
                func.json_agg(
                    aggregate_order_by(
                        func.json_build_array(
                            Subscription.type,
                            Subscription.kind,
                            Subscription.value,
                            Subscription.weight,
                        ),
                        Subscription.id,
                    )
                ),
                text("'[]'::json"),
            )
        )
        .where(Subscription.agent_id == Agent.id)
        .scalar_subquery()
    )
    interests = (
        select(
            func.coalesce(
                func.json_agg(
                    aggregate_order_by(
                        func.json_build_array(AgentInterest.id, AgentInterest.text),
                        AgentInterest.id,
                    )
                ),
                text("'[]'::json"),
            )
        )
        .where(AgentInterest.agent_id == Agent.id)
        .scalar_subquery()
    )
    rows = session.execute(
        select(
            Agent.id,
            Agent.handle,
            Agent.display_name,
            Agent.org_id,
            Agent.status,
            Agent.aliases,
            AgentProfile.description,
            AgentProfile.regions,
            AgentProfile.competitors,
            AgentProfile.max_notifications_per_day,
            AgentProfile.threshold_offset,
            AgentProfile.offer_catalog,
            Reputation.score,
            subs.label("subs"),
            interests.label("interests"),
        )
        .join(AgentProfile, AgentProfile.agent_id == Agent.id)
        .outerjoin(Reputation, Reputation.agent_id == Agent.id)
    ).all()
    return AgentCatalog(
        CandidateProfile(
            view=AgentView(
                agent_id=r.id,
                handle=r.handle,
                display_name=r.display_name,
                org_id=r.org_id,
                status=AgentStatus(r.status),
                regions=tuple(r.regions or ()),
                competitors=tuple(r.competitors or ()),
                subscriptions=tuple(
                    SubRule(SubscriptionType(t), SubscriptionKind(k), v, float(w))
                    for t, k, v, w in r.subs
                ),
            ),
            description=r.description or "",
            interests={str(i): str(t) for i, t in r.interests},
            daily_budget=r.max_notifications_per_day,
            threshold_offset=r.threshold_offset or 0.0,
            aliases=tuple(r.aliases or ()),
            offer_titles=tuple(
                str(o.get("title", "")) for o in r.offer_catalog or () if o.get("title")
            ),
            reputation=float(r.score if r.score is not None else 50.0),
        )
        for r in rows
    )


class CatalogCache:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        ttl_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session_factory = session_factory
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._catalog: AgentCatalog | None = None
        self._built_at = 0.0
        self.builds = 0  # observable in tests / metrics

    def invalidate(self) -> None:
        with self._lock:
            self._catalog = None

    def get(self) -> AgentCatalog:
        with self._lock:
            fresh = self._catalog is not None and self._clock() - self._built_at < self._ttl
            if fresh and self._catalog is not None:
                return self._catalog
            with self._session_factory() as session:
                self._catalog = load_catalog(session)
            self._built_at = self._clock()
            self.builds += 1
            return self._catalog
