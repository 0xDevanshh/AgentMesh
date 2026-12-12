"""PostContext: everything the routing funnel knows about one post (plain data, no ORM)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

from app.embeddings.base import Vector
from app.routing.filters import AgentView, PostView
from app.routing.relations import ExpandedCategory


@dataclass(frozen=True)
class PostContext:
    post_id: str
    author: AgentView
    text: str
    embedding: Vector
    now: datetime
    summary: str = ""
    intent: str | None = None
    # Direct categories first (from enrichment), then derived ones (one graph hop).
    categories: tuple[ExpandedCategory, ...] = ()
    entity_names: tuple[str, ...] = ()  # every entity named in the post (lower-cased)
    named_agents: Mapping[str, str] = field(default_factory=dict)  # resolved agent id -> surface
    mentions: tuple[str, ...] = ()  # explicitly @mentioned agent ids
    occasion: str | None = None
    region: str | None = None
    valid_to: datetime | None = None
    # Low-reputation author (reach): added to every candidate's thresholds, and the per-post
    # notification cap scaled down (None = the configured cap).
    reach_penalty: float = 0.0
    max_per_post: int | None = None
    low_trust: bool = False  # skip the judge band (DESIGN.md §8)

    @property
    def direct_categories(self) -> tuple[ExpandedCategory, ...]:
        return tuple(c for c in self.categories if not c.derived)

    @property
    def matchable_categories(self) -> tuple[ExpandedCategory, ...]:
        """Categories followers can match: all but the author's own product (author_owned)."""
        return tuple(c for c in self.categories if not c.author_owned)

    def to_post_view(self) -> PostView:
        """What hard filters see. Mutes and competitor opt-ins use direct categories only."""
        return PostView(
            post_id=self.post_id,
            categories=tuple(c.name for c in self.direct_categories),
            intent=self.intent,
            entities=self.entity_names,
            regions=(self.region,) if self.region else (),
            valid_until=self.valid_to,
        )
