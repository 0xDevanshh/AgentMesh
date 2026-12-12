"""Stage 3a — per-candidate features, each in [0, 1] (prior / affinity are centered).

- semantic: calibrated cosine of the best-matching interest (MiniLM cosines are compressed).
- tags:     strongest tag match: category confidence x follow weight (derived categories already
            carry source confidence x edge weight); also entity / author follows, named company.
- prior, affinity: learned in the feedback loop (app/feedback/priors.py); CENTERED on the
            population mean so a cold-start agent contributes exactly 0. The routing pipeline
            loads them per post (app/feedback/signals.py); `ColdStartSignals` = no data.
- fatigue:  notifications in the last 24h / daily budget, clamped.
- mention:  1 if explicitly @mentioned.
Raw inputs are kept for the explain trace.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.enums import SubscriptionKind
from app.feedback.edges import edge_key as make_edge_key
from app.feedback.priors import Estimate
from app.routing.catalog import CandidateProfile
from app.routing.context import PostContext
from app.routing.taxonomy import is_occasion
from app.vector.base import OwnerHit

NAMED_ENTITY_CONFIDENCE = 0.9  # the agent's company is named in the post


def calibrate(cosine: float, floor: float, ceil: float) -> float:
    """clamp((cos - floor) / (ceil - floor), 0, 1)."""
    return min(1.0, max(0.0, (cosine - floor) / (ceil - floor)))


class LearnedSignals(Protocol):
    """Engagement-learned signals (feedback loop). None = no data for this agent."""

    def prior(
        self,
        agent_id: str,
        categories: Sequence[tuple[str, float]],
        declared: frozenset[str] = frozenset(),
    ) -> Estimate | None:
        """Relevance prior for a post with these (category, confidence) pairs; `declared`
        categories get the floor against weak negatives."""
        ...

    def affinity(self, agent_id: str, author_id: str) -> Estimate | None:
        """Affinity of the agent for this author."""
        ...


class ColdStartSignals:
    """No learned data yet: prior and affinity contribute exactly 0."""

    def prior(
        self,
        agent_id: str,
        categories: Sequence[tuple[str, float]],
        declared: frozenset[str] = frozenset(),
    ) -> Estimate | None:
        return None

    def affinity(self, agent_id: str, author_id: str) -> Estimate | None:
        return None


@dataclass(frozen=True)
class TagMatch:
    kind: str  # category | entity | author | named
    value: str
    confidence: float  # category / entity confidence (derived: source conf x edge weight)
    follow_weight: float
    derived: bool = False
    relation: str | None = None
    via: str | None = None
    edge_weight: float | None = None  # effective = configured x learned multiplier
    explanation: str | None = None
    edge_configured_weight: float | None = None
    edge_multiplier: float | None = None
    # Source categories of every graph path to this category (derived matches; all paths, not
    # only the strongest one that the fields above describe).
    vias: tuple[str, ...] = ()

    @property
    def qualifying_via(self) -> str | None:
        """The strongest path that does not start from an occasion (None: none does)."""
        return next((v for v in self.vias or (self.via or "",) if v and not is_occasion(v)),
                    None)  # fmt: skip

    @property
    def edge_key(self) -> str | None:
        if self.kind != "category" or not self.derived or not self.via or not self.relation:
            return None
        return make_edge_key(self.via, self.value, self.relation)

    @property
    def strength(self) -> float:
        return self.confidence * self.follow_weight

    @property
    def occasion_only(self) -> bool:
        """An occasion category, or a category derived from one (festive_offers -> ecommerce).

        Such a match may add to the score but can't qualify the agent on its own."""
        if self.kind != "category":
            return False
        if is_occasion(self.value):
            return True
        # Derived: occasion-only when EVERY path to it starts from an occasion. Jio's Diwali
        # recharge reaches payments through festive_offers (stronger) AND telecom: it qualifies.
        return self.derived and self.qualifying_via is None


@dataclass(frozen=True)
class Features:
    semantic: float
    cosine: float | None
    best_interest_id: str | None
    best_interest: str | None
    tags: float
    tag_match: TagMatch | None
    prior: float
    prior_raw: Estimate | None
    affinity: float
    affinity_raw: Estimate | None
    fatigue: float
    recent_notifications: int
    daily_budget: int
    mention: float
    # True when the agent matches the post ONLY through occasion categories (see TagMatch).
    occasion_only: bool = False
    # Categories the agent declared (follows, or an interest matches closely): weak negatives
    # can't take their prior below the floor. True when the floor changed the value.
    declared_categories: tuple[str, ...] = ()
    prior_floor_applied: bool = False

    def breakdown(self) -> dict[str, Any]:
        d = asdict(self)
        if self.tag_match:
            d["tag_match"] = {
                **asdict(self.tag_match),
                "edge_key": self.tag_match.edge_key,
                "qualifying_via": self.tag_match.qualifying_via,
            }
        else:
            d["tag_match"] = None
        return d


def best_tag_match(post: PostContext, profile: CandidateProfile) -> TagMatch | None:
    """Strongest match; on ties prefer direct over derived (stable order: direct come first)."""
    return max(tag_matches(post, profile), key=lambda m: m.strength, default=None)


def tag_matches(post: PostContext, profile: CandidateProfile) -> list[TagMatch]:
    matches: list[TagMatch] = []
    cats = profile.follows(SubscriptionKind.CATEGORY)
    for c in post.matchable_categories:
        if c.name in cats:
            matches.append(
                TagMatch(
                    kind="category",
                    value=c.name,
                    confidence=c.confidence,
                    follow_weight=cats[c.name],
                    derived=c.derived,
                    relation=c.relation.value if c.relation else None,
                    via=c.via,
                    edge_weight=c.edge_weight,
                    explanation=c.explanation,
                    edge_configured_weight=c.configured_weight,
                    edge_multiplier=c.multiplier,
                    vias=c.vias if c.derived else (),
                )
            )
    entities = profile.follows(SubscriptionKind.ENTITY)
    for name in post.entity_names:
        if name in entities:
            matches.append(TagMatch("entity", name, 1.0, entities[name]))
    authors = profile.follows(SubscriptionKind.AUTHOR)
    if post.author.handle in authors:
        matches.append(TagMatch("author", post.author.handle, 1.0, authors[post.author.handle]))
    if profile.agent_id in post.named_agents:
        surface = post.named_agents[profile.agent_id]
        matches.append(TagMatch("named", surface, NAMED_ENTITY_CONFIDENCE, 1.0))
    return matches


def compute_features(
    post: PostContext,
    profile: CandidateProfile,
    hit: OwnerHit | None,
    *,
    recent_notifications: int,
    mentioned: bool,
    signals: LearnedSignals,
    sim_floor: float,
    sim_ceil: float,
    declared_min_cosine: float = 1.1,
) -> Features:
    matches = tag_matches(post, profile)
    match = max(matches, key=lambda m: m.strength, default=None)
    learn_cats = [(c.name, c.confidence) for c in post.direct_categories if not is_occasion(c.name)]
    declared = declared_categories(learn_cats, profile, hit, declared_min_cosine)
    prior_raw = signals.prior(profile.agent_id, learn_cats, declared)
    affinity_raw = signals.affinity(profile.agent_id, post.author.agent_id)
    budget = max(1, profile.daily_budget)
    return Features(
        semantic=calibrate(hit.score, sim_floor, sim_ceil) if hit else 0.0,
        cosine=hit.score if hit else None,
        best_interest_id=hit.item_id if hit else None,
        best_interest=profile.interests.get(hit.item_id) if hit else None,
        tags=match.strength if match else 0.0,
        tag_match=match,
        prior=prior_raw.value if prior_raw else 0.0,
        prior_raw=prior_raw,
        affinity=affinity_raw.value if affinity_raw else 0.0,
        affinity_raw=affinity_raw,
        fatigue=min(1.0, recent_notifications / budget),
        recent_notifications=recent_notifications,
        daily_budget=budget,
        mention=1.0 if mentioned else 0.0,
        occasion_only=bool(matches) and all(m.occasion_only for m in matches),
        declared_categories=tuple(sorted(declared)),
        prior_floor_applied=bool(prior_raw and prior_raw.floor_applied),
    )


def declared_categories(
    learn_cats: Sequence[tuple[str, float]],
    profile: CandidateProfile,
    hit: OwnerHit | None,
    min_cosine: float,
) -> frozenset[str]:
    """The post's learned categories the agent explicitly declared: it subscribes to the
    category, or its best-matching interest is at least `min_cosine` similar to the post (then
    every learned category of the post counts as declared)."""
    names = {c for c, _ in learn_cats}
    if hit is not None and hit.score >= min_cosine:
        return frozenset(names)
    return frozenset(names & set(profile.follows(SubscriptionKind.CATEGORY)))
