"""The eval's world: the 15 seed agents as a routing catalog plus an in-memory vector index.

Built straight from data/seed/agents.json (what `make seed` loads), so the eval is reproducible
and never reads the dev database (whose profiles drift with demos and learned offsets). Agent ids
are the handles. Interest vectors come from the same embedder as production (MiniLM by default).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from app.embeddings.base import Embedder, Vector
from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.routing.catalog import AgentCatalog, CandidateProfile
from app.routing.filters import AgentView, SubRule
from app.services.seeding import load_seed_specs
from app.vector.base import OwnerHit

DEFAULT_DAILY_BUDGET = 30


class MemoryIndex:
    """VectorIndex over a fixed set of (owner, item, vector): exact max-over-items cosine."""

    def __init__(self, items: list[tuple[str, str, Vector]]) -> None:
        self._owners = [o for o, _, _ in items]
        self._items = [i for _, i, _ in items]
        self._m = np.stack([v for _, _, v in items]).astype(np.float32)

    def _best(self, query: Vector) -> dict[str, OwnerHit]:
        sims = self._m @ np.asarray(query, dtype=np.float32)
        best: dict[str, OwnerHit] = {}
        for owner, item, sim in zip(self._owners, self._items, sims.tolist(), strict=True):
            if owner not in best or sim > best[owner].score:
                best[owner] = OwnerHit(owner, float(sim), item)
        return best

    def search(self, query: Vector, top_k: int, min_score: float = -1.0) -> list[OwnerHit]:
        hits = [h for h in self._best(query).values() if h.score >= min_score]
        return sorted(hits, key=lambda h: -h.score)[:top_k]

    def score_owners(self, query: Vector, owner_ids: Iterable[str]) -> dict[str, OwnerHit]:
        wanted = set(owner_ids)
        return {o: h for o, h in self._best(query).items() if o in wanted}


@dataclass(frozen=True)
class World:
    catalog: AgentCatalog
    index: MemoryIndex
    handles: tuple[str, ...]

    def profile(self, handle: str) -> CandidateProfile:
        p = self.catalog.by_handle(handle)
        if p is None:
            raise KeyError(handle)
        return p

    def with_offsets(self, offsets: dict[str, float]) -> World:
        """A copy whose profiles carry learned per-agent threshold offsets (warm start)."""
        profiles = [
            replace(self.profile(h), threshold_offset=offsets.get(h, 0.0)) for h in self.handles
        ]
        return World(AgentCatalog(profiles), self.index, self.handles)


def build_world(embedder: Embedder, extra_interests: dict[str, list[str]] | None = None) -> World:
    """Seed specs -> catalog (category follows, interests, offers) + interest vectors."""
    profiles: list[CandidateProfile] = []
    texts: list[tuple[str, str, str]] = []  # (owner, item id, text)
    for spec in load_seed_specs():
        subs = tuple(
            SubRule(SubscriptionType.FOLLOW, SubscriptionKind.CATEGORY, c, 1.0)
            for c in spec.categories or []
        )
        interests = [i.text for i in spec.interests or []]
        interests += (extra_interests or {}).get(spec.handle, [])
        ids = {f"{spec.handle}:{n}": t for n, t in enumerate(interests)}
        texts += [(spec.handle, i, t) for i, t in ids.items()]
        profiles.append(
            CandidateProfile(
                view=AgentView(
                    agent_id=spec.handle,
                    handle=spec.handle,
                    display_name=spec.display_name,
                    org_id=spec.org_id,
                    status=AgentStatus.ACTIVE,
                    regions=tuple(spec.regions),
                    competitors=tuple(spec.competitors),
                    subscriptions=subs,
                ),
                description=spec.description,
                interests=ids,
                daily_budget=spec.max_notifications_per_day or DEFAULT_DAILY_BUDGET,
                aliases=tuple(spec.aliases),
                offer_titles=tuple(o.title for o in spec.offer_catalog if o.title),
            )
        )
    vectors = embedder.embed([t for _, _, t in texts])
    index = MemoryIndex([(o, i, v) for (o, i, _), v in zip(texts, vectors, strict=True)])
    return World(AgentCatalog(profiles), index, tuple(p.view.handle for p in profiles))
