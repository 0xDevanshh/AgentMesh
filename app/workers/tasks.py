"""Post pipeline jobs: moderate_post -> enrich_post -> route_post (-> deliver_notifications).

Each handler is idempotent (safe to re-run after a crash). Its writes go through `ctx.write` and
run as one statement with the job's completion and the next stage's job (already claimed, so the
same worker runs it next; app/workers/queue.py).
- moderate_post: STUB, approves everything (real moderation: Prompt 7). Autocommit, 1 round trip.
- enrich_post:   DESIGN.md §5 stage 1 (LLM + rules fallback + embedding). Autocommit: 1 read +
                 1 write; the author and the agent directory come from the catalog cache.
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
from app.enums import ModerationStatus, PostType, RoutingStatus, SubscriptionKind
from app.routing.enrichment import Enricher
from app.routing.pipeline import RoutingPipeline
from app.routing.rules_enricher import EnrichmentInput
from app.services.catalog import CatalogCache
from app.workers.queue import JobContext, SQLJobQueue

log = logging.getLogger(__name__)

MODERATE_POST = "moderate_post"
ENRICH_POST = "enrich_post"
ROUTE_POST = "route_post"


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
        queue.register(
            MODERATE_POST, self.moderate_post, on_failed=mark_post_failed, transactional=False
        )
        queue.register(
            ENRICH_POST, self.enrich_post, on_failed=mark_post_failed, transactional=False
        )
        queue.register(ROUTE_POST, self.route_post, on_failed=mark_post_failed)

    def moderate_post(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        post_id = payload["post_id"]
        # STUB: approve everything. Prompt 7 replaces this with rules + LLM classification,
        # setting moderation_status=quarantined (and stopping the chain) for violations.
        # A deleted post updates nothing here and is skipped by enrich_post.
        approve = {
            "moderation_status": ModerationStatus.APPROVED,
            "routing_status": RoutingStatus.MODERATED,
        }
        ctx.write(update(Post).where(Post.id == post_id).values(**approve))
        ctx.enqueue(ENRICH_POST, {"post_id": post_id}, subject_id=post_id)

    def enrich_post(self, ctx: JobContext, payload: dict[str, Any]) -> None:
        post_id = payload["post_id"]
        post = ctx.session.execute(
            select(Post.body, Post.post_type, Post.author_agent_id, Post.expires_at).where(
                Post.id == post_id
            )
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
            "created_at": utcnow(),
        }
        upsert = pg_insert(PostEnrichment).values(post_id=post_id, **values)
        ctx.write(upsert.on_conflict_do_update(index_elements=["post_id"], set_=values))
        ctx.write(
            update(Post).where(Post.id == post_id).values(routing_status=RoutingStatus.ENRICHED)
        )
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
