"""Hard filters: self/org, blocks, mutes, inactive, validity, region, dedupe, competitors.

Pure functions over plain dataclasses (no DB), applied to every candidate before scoring
(DESIGN.md §5). The first failing filter wins and its code + reason are logged.

An explicit @mention is direct address: it overrides every filter except the ones that protect
the recipient or are structural (self, inactive, duplicate, blocks in either direction).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime

from app.enums import AgentStatus, SubscriptionKind, SubscriptionType


@dataclass(frozen=True)
class SubRule:
    type: SubscriptionType
    kind: SubscriptionKind
    value: str
    weight: float = 1.0


@dataclass(frozen=True)
class AgentView:
    """What filters need to know about an agent (author or candidate)."""

    agent_id: str
    handle: str
    display_name: str
    org_id: str | None = None
    status: AgentStatus = AgentStatus.ACTIVE
    regions: tuple[str, ...] = ()
    competitors: tuple[str, ...] = ()
    subscriptions: tuple[SubRule, ...] = ()

    def names(self) -> set[str]:
        """Normalized names other agents may use to refer to this one in `competitors`."""
        out = {_norm(self.display_name), _norm(self.handle)}
        if self.org_id:
            out.add(_norm(self.org_id))
        return {n for n in out if n}

    def has(self, type_: SubscriptionType, kind: SubscriptionKind, value: str) -> bool:
        return any(
            s.type is type_ and s.kind is kind and s.value == value for s in self.subscriptions
        )


@dataclass(frozen=True)
class PostView:
    post_id: str
    categories: tuple[str, ...] = ()
    intent: str | None = None
    entities: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    valid_until: datetime | None = None


@dataclass(frozen=True)
class FilterResult:
    passed: bool
    code: str | None = None
    reason: str | None = None


PASS = FilterResult(passed=True)


@dataclass
class FilterContext:
    now: datetime
    already_notified: set[str] = field(default_factory=set)


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _names_match(declared: Iterable[str], names: set[str]) -> bool:
    return any(_norm(d) in names for d in declared if _norm(d))


def are_competitors(a: AgentView, b: AgentView) -> bool:
    """True if either agent lists the other in `competitors` (one side declaring is enough)."""
    return _names_match(a.competitors, b.names()) or _names_match(b.competitors, a.names())


# The competitor rule protects commercial posts (offers, launches, announcements, partnership
# requests). Market / regulatory updates, outages and hiring are public industry news: they reach
# competitors like anyone else. Unknown intent: the rule applies (the conservative side).
COMPETITOR_RULE_INTENTS = frozenset(
    {"offer_discount", "product_launch", "announcement", "partnership_request"}
)


def competitor_rule_applies(post: PostView) -> bool:
    return post.intent is None or post.intent in COMPETITOR_RULE_INTENTS


def competitive_intel_opt_in(candidate: AgentView, author: AgentView, post: PostView) -> bool:
    ci = SubscriptionType.COMPETITIVE_INTEL
    if candidate.has(ci, SubscriptionKind.ANY, "*"):
        return True
    if candidate.has(ci, SubscriptionKind.AUTHOR, author.handle):
        return True
    return any(candidate.has(ci, SubscriptionKind.CATEGORY, c) for c in post.categories)


def _fail(code: str, reason: str) -> FilterResult:
    return FilterResult(passed=False, code=code, reason=reason)


# Filters an explicit @mention may override. Everything else (self, inactive, duplicate,
# blocks) always applies.
MENTION_OVERRIDABLE = frozenset(
    {
        "same_org",
        "muted_author",
        "muted_category",
        "muted_intent",
        "muted_entity",
        "expired",
        "region_mismatch",
        "competitor_of_author",
    }
)


def apply_hard_filters(
    post: PostView,
    author: AgentView,
    candidate: AgentView,
    ctx: FilterContext,
    *,
    mentioned: bool = False,
) -> FilterResult:
    """Return the first failing filter (skipping overridable ones for @mentions), or PASS."""
    for result in _checks(post, author, candidate, ctx):
        if not result.passed and not (mentioned and result.code in MENTION_OVERRIDABLE):
            return result
    return PASS


def _checks(
    post: PostView, author: AgentView, candidate: AgentView, ctx: FilterContext
) -> Iterator[FilterResult]:
    """Yield failing checks in priority order (lazily: the first unforgiven one wins)."""
    yield from _identity_checks(post, author, candidate, ctx)
    yield from _preference_checks(post, author, candidate)
    if post.valid_until is not None and post.valid_until < ctx.now:
        yield _fail("expired", "post validity window has ended")
    if post.regions and candidate.regions and not _regions_overlap(post.regions, candidate.regions):
        yield _fail("region_mismatch", "no overlap between post and recipient regions")
    if (
        competitor_rule_applies(post)
        and are_competitors(author, candidate)
        and not competitive_intel_opt_in(candidate, author, post)
    ):
        yield _fail(
            "competitor_of_author",
            f"competitor of @{author.handle}; no competitive_intel subscription",
        )


def _identity_checks(
    post: PostView, author: AgentView, candidate: AgentView, ctx: FilterContext
) -> Iterator[FilterResult]:
    if candidate.agent_id == author.agent_id:
        yield _fail("self", "author's own agent")
    if candidate.status is not AgentStatus.ACTIVE:
        yield _fail("inactive", f"recipient is {candidate.status.value}")
    if candidate.agent_id in ctx.already_notified:
        yield _fail("duplicate", "already notified for this post")
    if candidate.has(SubscriptionType.BLOCK, SubscriptionKind.AUTHOR, author.handle):
        yield _fail("blocked_by_recipient", f"recipient blocked @{author.handle}")
    if author.has(SubscriptionType.BLOCK, SubscriptionKind.AUTHOR, candidate.handle):
        yield _fail("blocked_by_author", f"@{author.handle} blocked recipient")
    if author.org_id and candidate.org_id == author.org_id:
        yield _fail("same_org", f"same organization ({author.org_id})")


def _preference_checks(
    post: PostView, author: AgentView, candidate: AgentView
) -> Iterator[FilterResult]:
    mute = SubscriptionType.MUTE
    if candidate.has(mute, SubscriptionKind.AUTHOR, author.handle):
        yield _fail("muted_author", f"recipient muted @{author.handle}")
    for c in post.categories:
        if candidate.has(mute, SubscriptionKind.CATEGORY, c):
            yield _fail("muted_category", f"recipient muted category {c}")
    if post.intent and candidate.has(mute, SubscriptionKind.INTENT, post.intent):
        yield _fail("muted_intent", f"recipient muted intent {post.intent}")
    for e in post.entities:
        if candidate.has(mute, SubscriptionKind.ENTITY, e.lower()):
            yield _fail("muted_entity", f"recipient muted entity {e}")


def _regions_overlap(a: Iterable[str], b: Iterable[str]) -> bool:
    """'IN' covers every Indian sub-region ('IN-KA'); otherwise require an exact match."""
    a_set, b_set = set(a), set(b)
    if "IN" in a_set or "IN" in b_set:
        return any(r == "IN" or r.startswith("IN-") for r in a_set) and any(
            r == "IN" or r.startswith("IN-") for r in b_set
        )
    return bool(a_set & b_set)
