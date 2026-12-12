"""Stage 2 — candidate generation (recall): tag index + ANN top-K + mentions / named entities.

Each candidate records every source that produced it. If the union exceeds `max_candidates`, the
strongest are kept: mentions, then named companies, then by a cheap pre-score using the same
weights as the final score (w_tags x best tag strength + w_semantic x calibrated ANN cosine), so
a strong tag-only partner is never cut in favour of a weak ANN-only hit. The cut is in metrics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from app.enums import CandidateSource, SubscriptionKind
from app.routing.catalog import AgentCatalog
from app.routing.context import PostContext
from app.vector.base import OwnerHit, VectorIndex


@dataclass
class Candidate:
    agent_id: str
    sources: set[CandidateSource] = field(default_factory=set)
    ann_hit: OwnerHit | None = None
    tag_strength: float = 0.0  # best (category confidence x follow weight) seen in the tag index
    prescore: float = 0.0

    @property
    def mentioned(self) -> bool:
        return CandidateSource.MENTION in self.sources

    def sorted_sources(self) -> list[str]:
        return sorted(s.value for s in self.sources)


@dataclass(frozen=True)
class CandidateSet:
    candidates: list[Candidate]
    by_source: dict[str, int]  # before the cap; a candidate counts once per source
    before_cap: int


@dataclass(frozen=True)
class CandidateConfig:
    top_k: int
    max_candidates: int
    sim_floor: float
    sim_ceil: float
    w_semantic: float = 0.40
    w_tags: float = 0.35


def _priority(c: Candidate) -> tuple[int, int, float]:
    return (int(c.mentioned), int(CandidateSource.ENTITY in c.sources), c.prescore)


def generate_candidates(
    post: PostContext, catalog: AgentCatalog, index: VectorIndex, cfg: CandidateConfig
) -> CandidateSet:
    found: dict[str, Candidate] = {}

    def add(agent_id: str, source: CandidateSource, strength: float = 0.0) -> Candidate | None:
        if agent_id not in catalog:  # e.g. index entry for an agent deleted since
            return None
        cand = found.setdefault(agent_id, Candidate(agent_id))
        cand.sources.add(source)
        cand.tag_strength = max(cand.tag_strength, strength)
        return cand

    # (a) tag index: direct + derived categories, entities named in the post, the author.
    tags = catalog.tag_index
    for cat in post.matchable_categories:
        for agent_id, weight in tags.lookup(SubscriptionKind.CATEGORY, cat.name).items():
            add(agent_id, CandidateSource.TAG, cat.confidence * weight)
    for name in post.entity_names:
        for agent_id, weight in tags.lookup(SubscriptionKind.ENTITY, name).items():
            add(agent_id, CandidateSource.TAG, weight)
    for agent_id, weight in tags.lookup(SubscriptionKind.AUTHOR, post.author.handle).items():
        add(agent_id, CandidateSource.TAG, weight)

    # (b) ANN over interest embeddings; below SIM_FLOOR the semantic feature would be 0 anyway.
    for hit in index.search(post.embedding, top_k=cfg.top_k, min_score=cfg.sim_floor):
        cand = add(hit.owner_id, CandidateSource.ANN)
        if cand is not None:
            cand.ann_hit = hit

    # (c) explicit @mentions and companies named in the post.
    for agent_id in post.mentions:
        add(agent_id, CandidateSource.MENTION)
    for agent_id in post.named_agents:
        add(agent_id, CandidateSource.ENTITY)

    span = cfg.sim_ceil - cfg.sim_floor
    for c in found.values():
        sem = min(1.0, max(0.0, (c.ann_hit.score - cfg.sim_floor) / span)) if c.ann_hit else 0.0
        c.prescore = cfg.w_tags * c.tag_strength + cfg.w_semantic * sem
    by_source = Counter(s.value for c in found.values() for s in c.sources)
    # Stable tie-break on agent id so the cut is deterministic.
    ranked = sorted(sorted(found.values(), key=lambda c: c.agent_id), key=_priority, reverse=True)
    return CandidateSet(
        candidates=ranked[: cfg.max_candidates], by_source=dict(by_source), before_cap=len(ranked)
    )
