"""Post pipeline jobs: enrich_post (enrichment + moderation) -> route_post (-> deliver).

Each handler is idempotent (safe to re-run after a crash). Its writes go through `ctx.write` and
run as one statement with the job's completion and the next stage's job (already claimed, so the
same worker runs it next; app/workers/queue.py).
- enrich_post:   DESIGN.md §5 stage 1 + §8 moderation in ONE fast-tier LLM call (rules fallback
                 for both), embedding. The verdict is combined with the rule flags stored at
                 POST time: allow -> enriched + route_post; flag -> held (an admin decides);
                 block -> rejected (reason shown to the author). Autocommit: 1 read + 1 write;
                 the author and the agent directory come from the catalog cache.
                 (`moderate_post`, the old first stage, is an alias for queued legacy jobs.)
- route_post:    DESIGN.md §5 stages 2-4 (app/routing/pipeline.py). Transactional (HNSW settings
                 are transaction-local): BEGIN + 4 reads + 1 write + COMMIT.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.base import utcnow
from app.db.models import Post, PostEnrichment
from app.delivery.dispatcher import DELIVER_NOTIFICATIONS
from app.enums import (
    ModerationDecision,
    ModerationStatus,
    PostType,
    RoutingStatus,
    SubscriptionKind,
)
from app.routing.enrichment import Enricher
from app.routing.pipeline import RoutingPipeline
from app.routing.rules_enricher import EnrichmentInput
from app.safety.moderation import ModerationVerdict, combine_base
from app.services.catalog import CatalogCache
from app.workers.queue import JobContext, SQLJobQueue

log = logging.getLogger(__name__)

MODERATE_POST = "moderate_post"  # legacy first stage; runs enrich_post
ENRICH_POST = "enrich_post"
ROUTE_POST = "route_post"
FIRST_POST_JOB = ENRICH_POST

_ROUTING_FOR = {
    ModerationDecision.ALLOW: RoutingStatus.ENRICHED,
    ModerationDecision.FLAG: RoutingStatus.HELD,
    ModerationDecision.BLOCK: RoutingStatus.REJECTED,
}


def mark_post_failed(session: Session, payload: dict[str, Any], error: str) -> None:
    post = session.get(Post, payload.get("post_id"))
    if post is not None:
        post.routing_status = RoutingStatus.FAILED


class PostPipeline:
    def __init__(self, enricher: Enricher, router: RoutingPipeline, catalog: CatalogCache) -> None:
        self._enricher = enricher
        self._router = router
        self._catalog = catalog

    def register(self, queue: SQLJobQueue) -> None:
        for name in (ENRICH_POST, MODERATE_POST):
            queue.register(name, self.enrich_post, on_failed=mark_post_failed, transactional=False)
        queue.register(ROUTE_POST, self.route_post, on_failed=mark_post_failed)

    def enrich_post(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        post_id = payload["post_id"]
        post = ctx.session.execute(
            select(
                Post.body,
                Post.post_type,
                Post.author_agent_id,
                Post.expires_at,
                Post.moderation_labels,
                Post.moderation_reason,
            ).where(Post.id == post_id)
        ).first()
        if post is None:
            log.warning("post %s no longer exists; skipping", post_id)
            return
        catalog = self._catalog.get()
        author = catalog.get(post.author_agent_id)
        if author is None:  # registered in another process since the snapshot: refresh once
            self._catalog.invalidate()
            catalog = self._catalog.get()
            author = catalog.get(post.author_agent_id)
        if author is None:
            raise LookupError(f"author {post.author_agent_id} of post {post_id} not found")
        inp = EnrichmentInput(
            text=post.body,
            now=utcnow(),
            post_type=PostType(post.post_type) if post.post_type else None,
            author_handle=author.view.handle,
            author_display_name=author.view.display_name,
            author_description=author.description,
            author_categories=tuple(author.follows(SubscriptionKind.CATEGORY)),
            expires_at=post.expires_at,
            directory=catalog.directory(),
        )
        ctx.release()  # the LLM call runs with no transaction or connection held
        outcome = self._enricher.enrich(inp)
        data = outcome.data
        values: dict[str, Any] = {
            "categories": [c.name for c in data.categories],
            "category_confidence": {c.name: c.confidence for c in data.categories},
            "entities": [e.model_dump(mode="json") for e in data.entities],
            "intent": data.intent.value if data.intent else None,
            "region": data.region,
            "valid_from": data.valid_from,
            "valid_to": data.valid_to,
            "occasion": outcome.occasion,
            "summary": data.summary,
            "embedding": outcome.embedding,  # vector(384)
            "embedding_model": outcome.embedding_model,
            "enricher": outcome.path,
            "model": outcome.model,
            "llm_attempts": outcome.llm_attempts,
            "fallback_reason": outcome.fallback_reason,
            "category_sources": outcome.category_sources,
            "corrections": list(outcome.corrections),
            "created_at": utcnow(),
        }
        upsert = pg_insert(PostEnrichment).values(post_id=post_id, **values)
        ctx.write(upsert.on_conflict_do_update(index_elements=["post_id"], set_=values))
        # Rule FLAG hits stored at POST time (and coordinated-spam labels) are the base; the
        # LLM's verdict can only make it stricter.
        labels = list(post.moderation_labels or ())
        base = ModerationVerdict(
            ModerationDecision.FLAG if labels else ModerationDecision.ALLOW,
            tuple(labels),
            post.moderation_reason or "",
        )
        verdict = combine_base(base, outcome.moderation)
        # Only a pending post is decided here: a flood flag or an admin decision made in the
        # meantime stands (and route_post skips held / rejected posts).
        ctx.write(
            update(Post)
            .where(Post.id == post_id, Post.moderation_status == ModerationStatus.PENDING)
            .values(
                moderation_status=verdict.status,
                moderation_labels=list(verdict.labels),
                moderation_reason=verdict.reason or None,
                routing_status=_ROUTING_FOR[verdict.decision],
            )
        )
        if verdict.decision is ModerationDecision.ALLOW:
            ctx.enqueue(ROUTE_POST, {"post_id": post_id}, subject_id=post_id)

    def route_post(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        plan = self._router.route(ctx.session, payload["post_id"])
        if plan is None:  # gone, or already routed by an earlier run
            return
        for stmt in plan.writes:
            ctx.write(stmt)
        if plan.new_notifications:
            # One delivery job per post, committed with the notifications and chained: the same
            # worker runs it next, without a claim round trip.
            post_id = payload["post_id"]
            ctx.enqueue(DELIVER_NOTIFICATIONS, {"post_id": post_id}, subject_id=post_id)
