"""POST /v1/posts safety checks: synchronous rules, then ONE read that also spends a rate token.

1. In process, no I/O: rule checks (app/safety/rules.py) + impersonation (the catalog's entity
   directory). A BLOCK hit rejects the post (422); the attempt still spends a rate token and
   costs the author reputation (`rule_block`), in one statement.
2. One statement (`lookup`): the Idempotency-Key replay, the mentioned handles, the closest
   near-duplicate of the author's own last-24 h posts, other agents' near-identical posts from
   the last hour (coordinated spam), and the rate-limit token, as a data-modifying CTE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import String, cast, literal, null, select, union_all
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Agent, Post
from app.enums import AgentStatus, ModerationDecision, PostType
from app.routing.catalog import AgentCatalog
from app.safety import dedupe
from app.safety.auth_cache import Principal
from app.safety.impersonation import impersonation_hit
from app.safety.rate_limit import POSTS, Limit, bucket_upsert
from app.safety.reputation import is_low, rep_apply
from app.safety.rules import RuleHit, check_text

# Impersonation only concerns posts about the author's own business (or of unknown type).
_IMPERSONATION_TYPES = {None, PostType.OFFER, PostType.ANNOUNCEMENT}


class ContentRejectedError(Exception):
    def __init__(self, hits: Sequence[RuleHit]) -> None:
        super().__init__("; ".join(h.detail for h in hits))
        self.hits = list(hits)


class DuplicatePostError(Exception):
    def __init__(self, original_id: str) -> None:
        super().__init__(f"near-duplicate of your post {original_id} from the last 24 h")
        self.original_id = original_id


@dataclass(frozen=True)
class Existing:
    post_id: str
    fingerprint: str | None
    routing_status: str


@dataclass
class Lookup:
    existing: Existing | None = None
    found: dict[str, str] = field(default_factory=dict)  # handle -> agent id
    duplicate_of: str | None = None
    flood: dict[str, str] = field(default_factory=dict)  # other post id -> its author id
    tokens: float = 0.0
    allowed: bool = True


def post_limit(settings: Settings, author: Principal) -> Limit:
    low = is_low(author.reputation, settings.low_reputation)
    return Limit.hourly(settings.rate_limit_posts_per_hour, low_reputation=low)


def rule_hits(
    settings: Settings,
    author: Principal,
    text: str,
    post_type: PostType | None,
    explicit_mentions: list[str],
    catalog: AgentCatalog | None,
) -> list[RuleHit]:
    hits = check_text(
        text,
        own_domain=author.domain,
        allowlist=settings.link_allowlist_domains,
        extra_mentions=explicit_mentions,
    )
    if catalog is not None and post_type in _IMPERSONATION_TYPES:
        hit = impersonation_hit(text, catalog.directory(), catalog.same_org(author.agent_id))
        if hit is not None:
            hits.append(hit)
    return hits


def blocking(hits: Sequence[RuleHit]) -> list[RuleHit]:
    return [h for h in hits if h.decision is ModerationDecision.BLOCK]


def reject(
    session: Session, settings: Settings, author: Principal, hits: Sequence[RuleHit], now: datetime
) -> tuple[float, bool]:
    """One statement: the reputation penalty and the rate token for a rejected post."""
    limit = post_limit(settings, author)
    rate = bucket_upsert(author.agent_id, POSTS, limit, now)
    row = session.execute(
        select(rep_apply(author.agent_id, None, "rule_block", now), rate.c.tokens, rate.c.allowed)
        .select_from(rate)
        .add_cte(rate)
    ).one()
    session.commit()  # no-op on an autocommit session
    return float(row.tokens), bool(row.allowed)


def lookup(
    session: Session,
    settings: Settings,
    author: Principal,
    *,
    key: str | None,
    handles: list[str],
    vector: list[float],
    digest: str,
    now: datetime,
) -> Lookup:
    """The single read of a post create (see module docstring)."""
    rate = bucket_upsert(author.agent_id, POSTS, post_limit(settings, author), now)
    branches: list[Any] = [
        select(
            literal("rate", String).label("kind"),
            null().label("id"),
            cast(rate.c.tokens, String).label("value"),
            cast(rate.c.allowed, String).label("status"),
        ),
        dedupe.duplicate_branch(
            author.agent_id,
            vector,
            now,
            settings.duplicate_window_hours,
            settings.duplicate_similarity,
        ),
        dedupe.flood_branch(
            author.agent_id,
            digest,
            vector,
            now,
            settings.flood_window_minutes,
            settings.duplicate_similarity,
        ),
    ]
    if key:
        branches.append(
            select(
                literal("post", String).label("kind"),
                Post.id.label("id"),
                Post.idempotency_fingerprint.label("value"),
                Post.routing_status.label("status"),
            ).where(Post.author_agent_id == author.agent_id, Post.idempotency_key == key)
        )
    if handles:
        branches.append(
            select(
                literal("agent", String).label("kind"),
                Agent.id.label("id"),
                Agent.handle.label("value"),
                null().label("status"),
            ).where(Agent.handle.in_(handles), Agent.status != AgentStatus.SUSPENDED)
        )
    out = Lookup()
    for row in session.execute(union_all(*branches).add_cte(rate)):
        if row.kind == "rate":
            out.tokens = float(cast_float(row.value))
            out.allowed = row.status in ("true", "t", "True")
        elif row.kind == "dup" and row.id is not None:
            out.duplicate_of = row.id
        elif row.kind == "flood" and row.id is not None:
            out.flood[row.id] = row.value
        elif row.kind == "post":
            out.existing = Existing(row.id, row.value, row.status)
        elif row.kind == "agent":
            out.found[row.value] = row.id
    return out


def cast_float(value: str | None) -> float:
    try:
        return float(value) if value is not None else 0.0
    except ValueError:
        return 0.0
