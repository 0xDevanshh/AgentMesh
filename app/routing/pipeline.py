"""route_post orchestration: DB rows -> PostContext -> RoutingEngine -> planned writes.

Produces one routing_decisions row per candidate (features, score, decision, stage, reason), one
notification (status=queued) per notify, the post's routed status and per-post metrics. The
writes are returned as Core statements (`RoutePlan.writes`); the job queue runs them as ONE
statement together with the job's completion, inside the route job's transaction, so a crash or
retry leaves nothing half-written and re-running is safe.

Query budget (independent of the number of agents / candidates; see
tests/integration/test_routing_queries.py):
1. load: post + enrichment + already-notified agents + "routed before?" + the transaction-local
   pgvector settings, in one statement (then the read transaction is committed: the batched
   judge's LLM call runs with no transaction or connection held);
   Learned edge stats (app/feedback/edges.py) ride along as one aggregated column;
2. ANN search; 3. exact scores for tag/mention-only candidates; 4. one batched statement with the
   fatigue counts AND the learned stats (priors per (agent, category), author affinity, their
   population totals) for every candidate;
5. the combined write (decisions, notifications, post, enrichment, job done), run by the queue.
A re-run also deletes the previous decisions first (one more statement). The agent catalog comes
from the per-process cache (3 queries only when it is rebuilt).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import (
    ARRAY,
    Float,
    String,
    and_,
    cast,
    delete,
    exists,
    func,
    insert,
    literal,
    or_,
    select,
    text,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import UpdateBase

from app.config import Settings
from app.db.base import utcnow, uuid7
from app.db.models import (
    LearningStats,
    Notification,
    Post,
    PostEnrichment,
    RoutingDecisionRecord,
)
from app.db.query_stats import track_queries
from app.enums import (
    HIDDEN_ROUTING_STATUSES,
    Decision,
    EntityType,
    NotificationKind,
    NotificationStatus,
    RoutingStatus,
)
from app.feedback.edges import EdgeConfig, multipliers
from app.feedback.priors import Evidence
from app.feedback.signals import ALL_AUTHORS, StatsSignals, beta_config
from app.routing.catalog import AgentCatalog
from app.routing.context import PostContext
from app.routing.corrections import author_owned_categories
from app.routing.engine import CandidateData, RoutingEngine, RoutingResult
from app.routing.filters import AgentView
from app.routing.relations import CategoryGraph
from app.routing.taxonomy import is_occasion
from app.safety.reputation import learn_weight, reach_cap
from app.services.agents import load_agent, to_agent_view
from app.services.catalog import CatalogCache
from app.vector.pgvector_index import PgVectorIndex

log = logging.getLogger("app.routing")


@dataclass(frozen=True)
class _Loaded:
    post: Post
    enrichment: PostEnrichment
    already: frozenset[str]
    rerun: bool
    edge_stats: dict[str, Evidence] = field(default_factory=dict)


@dataclass
class RoutePlan:
    result: RoutingResult
    writes: list[UpdateBase] = field(default_factory=list)
    new_notifications: int = 0  # rows the writes insert (0 = nothing to deliver)


class RoutingPipeline:
    def __init__(
        self,
        engine: RoutingEngine,
        graph: CategoryGraph,
        catalog: CatalogCache,
        settings: Settings,
    ) -> None:
        self._engine = engine
        self._graph = graph
        self._catalog = catalog
        self._settings = settings
        self._beta = beta_config(settings)
        self._edges = EdgeConfig(min_outcomes=settings.edge_min_outcomes)

    def build_context(
        self,
        post: Post,
        enrichment: PostEnrichment,
        author: AgentView,
        now: datetime,
        edge_multipliers: Mapping[str, float] | None = None,
        reach_penalty: float = 0.0,
        max_per_post: int | None = None,
        low_trust: bool = False,
    ) -> PostContext:
        return build_post_context(
            self._graph, post, enrichment, author, now, edge_multipliers,
            reach_penalty=reach_penalty, max_per_post=max_per_post, low_trust=low_trust,
        )  # fmt: skip

    def _reach_penalty(self, catalog: AgentCatalog, author_id: str) -> float:
        """Low-reputation authors reach fewer agents: higher thresholds for their posts."""
        author = catalog.get(author_id)
        if author is not None and author.reputation < self._settings.low_reputation:
            return self._settings.reach_penalty
        return 0.0

    def _post_cap(self, catalog: AgentCatalog, author_id: str) -> int | None:
        """Low-reputation authors: per-post cap scaled by reputation / 50, at least 3."""
        author = catalog.get(author_id)
        if author is None or author.reputation >= self._settings.low_reputation:
            return None
        return reach_cap(self._settings.max_notifications_per_post, author.reputation)

    def _learn_weight(self, catalog: AgentCatalog, author_id: str, agent_id: str) -> float:
        recipient, author = catalog.get(agent_id), catalog.get(author_id)
        if recipient is None:
            return 1.0
        return learn_weight(
            recipient.reputation,
            same_org=author is not None and author.org == recipient.org,
            low_feedback_reputation=self._settings.low_feedback_reputation,
        )

    def _author_view(self, session: Session, catalog: AgentCatalog, author_id: str) -> AgentView:
        profile = catalog.get(author_id)
        return profile.view if profile else to_agent_view(load_agent(session, author_id))

    def _candidate_data(
        self, session: Session, ctx: PostContext, since: datetime, ids: list[str]
    ) -> CandidateData:
        """Statement 4: fatigue counts + learned stats for every candidate, one round trip."""
        cats = learn_categories(ctx)
        fatigue = (
            select(
                literal("fatigue").label("kind"),
                Notification.agent_id.label("subject"),
                literal("").label("key"),
                cast(func.count(), Float).label("alpha"),
                literal(0.0, Float).label("beta"),
                literal(0.0, Float).label("wn"),
            )
            .where(
                Notification.agent_id.in_(ids),
                Notification.created_at >= since,
                Notification.kind == NotificationKind.POST,  # comment items aren't fatigue
            )
            .group_by(Notification.agent_id)
        )
        learned = select(
            LearningStats.kind, LearningStats.subject, LearningStats.key,
            LearningStats.alpha, LearningStats.beta, LearningStats.wn,
        ).where(
            or_(
                and_(
                    LearningStats.kind == "category",
                    LearningStats.subject.in_([*ids, ""]),
                    LearningStats.key.in_(cats or [""]),
                ),
                and_(
                    LearningStats.kind == "author",
                    or_(
                        and_(LearningStats.subject.in_(ids),
                             LearningStats.key == ctx.author.agent_id),
                        and_(LearningStats.subject == "", LearningStats.key == ALL_AUTHORS),
                    ),
                ),
            )
        )  # fmt: skip
        recent: dict[str, int] = {}
        signals = StatsSignals(self._beta)
        for kind, subject, key, alpha, beta, wn in session.execute(union_all(fatigue, learned)):
            if kind == "fatigue":
                recent[subject] = int(alpha)
            else:
                signals.add(kind, subject, key, float(alpha), float(beta), float(wn))
        return CandidateData(recent, signals)

    def _load(self, session: Session, post_id: str) -> _Loaded | None:
        """Statement 1: everything routing needs about the post, plus the pgvector settings."""
        already = func.array(
            select(Notification.agent_id)
            .where(Notification.post_id == Post.id, Notification.kind == NotificationKind.POST)
            .scalar_subquery(),
            type_=ARRAY(String),
        )
        rerun = exists().where(RoutingDecisionRecord.post_id == Post.id)
        edges = (
            select(
                func.coalesce(
                    func.jsonb_object_agg(
                        LearningStats.key,
                        func.jsonb_build_array(LearningStats.alpha, LearningStats.beta),
                    ),
                    text("'{}'::jsonb"),
                )
            )
            .where(LearningStats.kind == "edge")
            .scalar_subquery()
        )
        settings = PgVectorIndex.transaction_settings(
            self._settings.ann_top_k, self._settings.ann_scan_multiplier
        )
        row = session.execute(
            select(
                Post,
                PostEnrichment,
                already.label("already"),
                rerun.label("rerun"),
                edges.label("edges"),
                *settings,
            )
            .join(PostEnrichment, PostEnrichment.post_id == Post.id, isouter=True)
            .where(Post.id == post_id)
        ).first()
        if row is None:
            return None
        post, enrichment = row[0], row[1]
        if enrichment is None:
            raise ValueError(f"post {post_id} has no enrichment")
        edge_stats = {k: Evidence(float(v[0]), float(v[1])) for k, v in (row.edges or {}).items()}
        return _Loaded(post, enrichment, frozenset(row.already or ()), bool(row.rerun), edge_stats)

    def route(self, session: Session, post_id: str) -> RoutePlan | None:
        # (route_post's job session; committed below before the judge's LLM call)
        """Route one post. None when it no longer exists or is already routed."""
        # The catalog cache uses its own session: time it separately (3 queries on a rebuild,
        # none when fresh) so a cold rebuild isn't misreported as in-process work.
        t_cat, builds = time.perf_counter(), self._catalog.builds
        catalog = self._catalog.get()
        catalog_ms = (time.perf_counter() - t_cat) * 1000
        with track_queries(session.connection()) as db:
            t0 = time.perf_counter()
            loaded = self._load(session, post_id)
            if loaded is None:
                log.warning("route_post %s: post no longer exists; skipping", post_id)
                return None
            if loaded.post.routing_status == RoutingStatus.ROUTED:
                log.info("route_post %s: already routed; skipping", post_id)
                return None
            if loaded.post.routing_status in HIDDEN_ROUTING_STATUSES:
                log.info("route_post %s: held or rejected by moderation; skipping", post_id)
                return None
            now = utcnow()
            ctx = self.build_context(
                loaded.post,
                loaded.enrichment,
                self._author_view(session, catalog, loaded.post.author_agent_id),
                now,
                multipliers(loaded.edge_stats, self._edges),
                reach_penalty=self._reach_penalty(catalog, loaded.post.author_agent_id),
                max_per_post=self._post_cap(catalog, loaded.post.author_agent_id),
                low_trust=self._reach_penalty(catalog, loaded.post.author_agent_id) > 0,
            )
            since = now - timedelta(hours=self._settings.fatigue_window_hours)
            prepared = self._engine.prepare(
                ctx,
                catalog,
                PgVectorIndex(
                    session, scan_multiplier=self._settings.ann_scan_multiplier, configured=True
                ),
                lambda ids: self._candidate_data(session, ctx, since, ids),
                already_notified=set(loaded.already),
            )
            if loaded.rerun:  # must precede the re-insert of the same (post, agent) keys
                session.execute(
                    delete(RoutingDecisionRecord).where(RoutingDecisionRecord.post_id == post_id)
                )
        # End the read transaction (and return the connection to the pool) right BEFORE the
        # judge's LLM call, if there is one: no transaction may stay open across an external
        # call (a rate-limit wait can be a minute). The job's combined write then opens a new,
        # short transaction. Without a judge call, reads and write share one transaction.
        result = self._engine.finish(ctx, prepared, before_external=session.commit)
        t_end = time.perf_counter()
        lat = result.metrics["latency_ms"]
        lat["total"] = round((t_end - t0) * 1000 + catalog_ms, 2)
        lat["total_excl_llm"] = round(lat["total"] - lat["judge_llm"], 2)
        lat["catalog"] = round(catalog_ms, 2)
        lat["catalog_rebuilt"] = self._catalog.builds != builds
        lat["db"] = round(db.ms, 2)
        lat["queries"] = db.statements + 1  # + the combined write the job queue runs
        lat["in_process"] = round(lat["total"] - catalog_ms - db.ms - lat["judge_llm"], 2)
        log.info("routing metrics %s", json.dumps(result.metrics, sort_keys=True))
        fresh = sum(
            o.decision is Decision.NOTIFY and o.agent_id not in loaded.already
            for o in result.outcomes
        )
        writes = self._writes(loaded, ctx, result, now, catalog)
        return RoutePlan(result, writes, new_notifications=fresh)

    def _writes(
        self,
        loaded: _Loaded,
        ctx: PostContext,
        result: RoutingResult,
        now: datetime,
        catalog: AgentCatalog,
    ) -> list[UpdateBase]:
        """Core statements for the job's single combined write (each row touched once)."""
        post_id = loaded.post.id
        expires = ctx.valid_to or now + timedelta(days=self._settings.notification_ttl_days)
        decisions: list[dict[str, Any]] = []
        notifications: list[dict[str, Any]] = []
        learn_cats = learn_categories(ctx)
        for o in result.outcomes:
            decisions.append(
                {
                    "post_id": post_id,
                    "agent_id": o.agent_id,
                    "stage_reached": o.stage,
                    "sources": list(o.sources),
                    "features": o.breakdown,
                    "score": o.score,
                    "decision": o.decision,
                    "reason": o.reason,
                    "created_at": now,
                }
            )
            if o.decision is Decision.NOTIFY and o.agent_id not in loaded.already:
                notifications.append(
                    {
                        "id": uuid7(),
                        "post_id": post_id,
                        "agent_id": o.agent_id,
                        "score": o.score,
                        "stage": o.stage,
                        "reason": o.reason,
                        "score_breakdown": _notification_breakdown(o.breakdown, o.suggested_angle),
                        "exploration": o.exploration,
                        "edge_key": o.edge_key,
                        "categories": learn_cats,
                        "awareness": o.awareness,
                        "learn_weight": self._learn_weight(
                            catalog, loaded.post.author_agent_id, o.agent_id
                        ),
                        "status": NotificationStatus.QUEUED,
                        "kind": NotificationKind.POST,
                        "expires_at": expires,
                        "created_at": now,
                    }
                )
        writes: list[UpdateBase] = [
            update(PostEnrichment)
            .where(PostEnrichment.post_id == post_id)
            .values(expanded_categories=[c.as_dict() for c in ctx.categories]),
            update(Post)
            .where(Post.id == post_id)
            .values(routing_status=RoutingStatus.ROUTED, routing_metrics=result.metrics),
        ]
        if decisions:
            writes.append(insert(RoutingDecisionRecord).values(decisions))
        if notifications:
            # A concurrent re-run can't double-notify: (post_id, agent_id) is unique.
            writes.append(
                pg_insert(Notification)
                .values(notifications)
                .on_conflict_do_nothing(
                    index_elements=["post_id", "agent_id"],
                    index_where=Notification.kind == NotificationKind.POST,
                )
            )
        return writes


def build_post_context(
    graph: CategoryGraph,
    post: Post,
    enrichment: PostEnrichment,
    author: AgentView,
    now: datetime,
    edge_multipliers: Mapping[str, float] | None = None,
    *,
    reach_penalty: float = 0.0,
    max_per_post: int | None = None,
    low_trust: bool = False,
) -> PostContext:
    """Post + enrichment rows -> the routing engine's input (also used by the offline eval)."""
    direct = dict(enrichment.category_confidence or {}) or {c: 0.5 for c in enrichment.categories}
    entities = enrichment.entities or []
    if enrichment.embedding is None:
        raise ValueError(f"post {post.id} enrichment has no embedding")
    return PostContext(
        post_id=post.id,
        author=author,
        text=post.body,
        embedding=np.asarray(enrichment.embedding, dtype=np.float32),
        now=now,
        summary=enrichment.summary,
        intent=enrichment.intent,
        categories=tuple(
            graph.expand(
                direct,
                enrichment.intent,
                edge_multipliers,
                no_expand=author_owned_categories(enrichment.corrections),
            )
        ),
        entity_names=tuple(dict.fromkeys(str(e["name"]).lower() for e in entities)),
        named_agents={
            str(e["resolved_agent_id"]): str(e["name"])
            for e in entities
            if e.get("resolved_agent_id") and e.get("type") == EntityType.COMPANY
        },
        mentions=tuple(post.mentions or ()),
        occasion=enrichment.occasion,
        region=enrichment.region,
        valid_to=enrichment.valid_to,
        reach_penalty=reach_penalty,
        max_per_post=max_per_post,
        low_trust=low_trust,
    )


def learn_categories(ctx: PostContext) -> list[str]:
    """The post's direct, non-occasion categories: the keys its outcomes teach (priors)."""
    return list(dict.fromkeys(c.name for c in ctx.direct_categories if not is_occasion(c.name)))


def _notification_breakdown(
    breakdown: Mapping[str, object], angle: str | None
) -> dict[str, object]:
    return {**breakdown, "suggested_angle": angle}
