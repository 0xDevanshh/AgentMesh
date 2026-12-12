"""Per-post evaluation: one shared enrichment, then the five routing strategies.

Every strategy sees the SAME enrichment of a post (computed once, cached on disk), so the
comparison isolates the routing logic. Strategies:
  1 embedding-only: calibrated max-interest cosine of the post TEXT (no LLM) >= t
  2 tags only: agents following a DIRECT category of the enrichment (no graph)
  3 tags + graph: agents following a direct OR derived category (one-hop graph expansion)
  4 full funnel without the judge: the production engine, gray band decided by score >= midpoint
  5 full funnel with the batched LLM judge (production)
Strategies 1-3 are raw matchers (only the author is excluded); 4-5 are the production engine
with its hard filters, scoring and decision stages.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.db.models import Post, PostEnrichment
from app.embeddings.base import Embedder
from app.enums import Decision, DecisionStage, PostType, SubscriptionKind
from app.routing.context import PostContext
from app.routing.engine import RoutingEngine, RoutingResult
from app.routing.enrichment import Enricher, EnrichmentOutcome
from app.routing.pipeline import build_post_context
from app.routing.relations import CategoryGraph
from app.routing.rules_enricher import EnrichmentInput
from app.safety.impersonation import impersonation_hit
from app.safety.rules import check_text
from eval.world import World

# The enrichment prompt includes "now": a fixed clock keeps prompts (and cache keys) stable.
EVAL_NOW = datetime(2026, 11, 2, 5, 0, tzinfo=UTC)
LABELS = ("must", "ok", "must_not")


@dataclass(frozen=True)
class EvalPost:
    id: str
    author: str
    type: str
    text: str
    mentions: tuple[str, ...]
    tags: tuple[str, ...]
    labels: Mapping[str, str]  # handle -> must | ok | must_not
    why: Mapping[str, str] = field(default_factory=dict)

    def having(self, label: str) -> set[str]:
        return {h for h, lab in self.labels.items() if lab == label}


def load_dataset(path: Path, handles: tuple[str, ...]) -> list[EvalPost]:
    posts = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        labels = {h: v["label"] for h, v in d["labels"].items()}
        expected = set(handles) - {d["author"]}
        if set(labels) != expected or any(v not in LABELS for v in labels.values()):
            raise ValueError(f"{d['id']}: every non-author agent needs one label in {LABELS}")
        posts.append(
            EvalPost(d["id"], d["author"], d["type"], d["text"], tuple(d.get("mentions", ())),
                     tuple(d.get("tags", ())), labels,
                     {h: v["why"] for h, v in d["labels"].items() if v.get("why")})
        )  # fmt: skip
    return posts


@dataclass
class Enriched:
    post: EvalPost
    outcome: EnrichmentOutcome
    row: PostEnrichment
    orm_post: Post
    rule_hits: list[str]
    text_embedding: Any  # np.ndarray, post text only (strategy 1)


class Evaluator:
    def __init__(self, world: World, graph: CategoryGraph, enricher: Enricher,
                 embedder: Embedder, sim_floor: float, sim_ceil: float) -> None:  # fmt: skip
        self.world, self.graph = world, graph
        self._enricher, self._embedder = enricher, embedder
        self._floor, self._ceil = sim_floor, sim_ceil

    # ---- shared enrichment ----

    def enrich(self, p: EvalPost) -> Enriched:
        author = self.world.profile(p.author)
        catalog = self.world.catalog
        inp = EnrichmentInput(
            text=p.text,
            now=EVAL_NOW,
            post_type=PostType(p.type),
            author_handle=author.view.handle,
            author_display_name=author.view.display_name,
            author_description=author.description,
            author_categories=tuple(author.follows(SubscriptionKind.CATEGORY)),
            directory=catalog.directory(),
        )
        out = self._enricher.enrich(inp)
        d = out.data
        row = PostEnrichment(
            post_id=p.id,
            categories=[c.name for c in d.categories],
            category_confidence={c.name: c.confidence for c in d.categories},
            entities=[e.model_dump(mode="json") for e in d.entities],
            intent=d.intent.value if d.intent else None,
            region=d.region,
            valid_from=d.valid_from,
            valid_to=None,  # labels judge relevance, not freshness: never expire in the eval
            occasion=out.occasion,
            summary=d.summary,
            embedding=out.embedding,
            corrections=list(out.corrections),
        )
        orm_post = Post(id=p.id, body=p.text, author_agent_id=p.author, mentions=list(p.mentions))
        hits = [
            f"{h.code}:{h.decision}"
            for h in check_text(p.text, own_domain=None, extra_mentions=p.mentions)
        ]
        if p.type in ("offer", "announcement"):
            imp = impersonation_hit(p.text, catalog.directory(), catalog.same_org(p.author))
            if imp is not None:
                hits.append(f"{imp.code}:{imp.decision}")
        vec = self._embedder.embed([p.text])[0]
        return Enriched(p, out, row, orm_post, hits, vec)

    def context(self, e: Enriched, world: World,
                edge_multipliers: Mapping[str, float] | None = None) -> PostContext:  # fmt: skip
        author = world.profile(e.post.author).view
        return build_post_context(self.graph, e.orm_post, e.row, author, EVAL_NOW,
                                  edge_multipliers)  # fmt: skip

    # ---- strategies 1-3 (raw matchers) ----

    def embedding_scores(self, e: Enriched) -> dict[str, float]:
        """Strategy 1: calibrated max-interest cosine of the post text, per agent."""
        hits = self.world.index.score_owners(e.text_embedding, self.world.handles)
        span = self._ceil - self._floor
        return {
            h: float(np.clip((hit.score - self._floor) / span, 0.0, 1.0))
            for h, hit in hits.items()
            if h != e.post.author
        }

    def tag_matches(self, ctx: PostContext, derived: bool) -> set[str]:
        """Strategies 2 / 3: agents following a direct (and optionally derived) category."""
        cats = {c.name for c in ctx.matchable_categories if derived or not c.derived}
        out = set()
        for h in self.world.handles:
            follows = self.world.profile(h).follows(SubscriptionKind.CATEGORY)
            if h != ctx.author.handle and cats & set(follows):
                out.add(h)
        return out

    # ---- strategies 4-5 (production engine) ----

    def funnel(self, engine: RoutingEngine, ctx: PostContext, world: World) -> RoutingResult:
        return engine.route(ctx, world.catalog, world.index, lambda ids: {})


def notified(result: RoutingResult) -> set[str]:
    return {o.handle for o in result.outcomes if o.decision is Decision.NOTIFY}


_BAND = {DecisionStage.MENTION, DecisionStage.JUDGE, DecisionStage.JUDGE_CAP,
         DecisionStage.JUDGE_FALLBACK, DecisionStage.EXPLORATION}  # fmt: skip


def stage_survival(result: RoutingResult, handle: str) -> tuple[bool, bool, bool, bool]:
    """(candidate, passed filters, in the notify-or-judge band, notified) for one agent."""
    o = next((x for x in result.outcomes if x.handle == handle), None)
    if o is None:
        return False, False, False, False
    passed = o.decision is not Decision.FILTERED
    band = passed and (o.stage in _BAND or (o.stage is DecisionStage.RULE
                                            and o.decision is Decision.NOTIFY))  # fmt: skip
    return True, passed, band, o.decision is Decision.NOTIFY


def outcome_row(result: RoutingResult, handle: str) -> dict[str, Any] | None:
    o = next((x for x in result.outcomes if x.handle == handle), None)
    if o is None:
        return None
    judge = o.breakdown.get("judge") or {}
    feats = o.breakdown.get("features") or {}
    return {
        "decision": o.decision.value,
        "stage": o.stage.value,
        "score": round(o.score, 3),
        "sources": o.sources,
        "reason": o.reason,
        "judge_reason": judge.get("reason"),
        "tag_match": feats.get("tag_match"),
        "semantic": feats.get("semantic"),
    }


def timed(fn: Any, *args: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000


def no_judge(engine_cfg: Any) -> Any:
    """Strategy 4's config: zero judge calls, so the whole gray band uses the midpoint rule."""
    return replace(engine_cfg, decision=replace(engine_cfg.decision, judge_max_calls=0))
