"""Near-duplicate and coordinated-spam checks at POST time (pure helpers + SQL branches).

- Near-duplicate: the author's own posts from the last DUPLICATE_WINDOW_HOURS whose raw-text
  embedding has cosine >= DUPLICATE_SIMILARITY with the new text -> 409 with the original id.
- Coordinated spam: the same or near-identical text (normalized-text hash, or cosine >= the same
  threshold) posted by FLOOD_MIN_AGENTS or more different agents within FLOOD_WINDOW_MINUTES
  -> every one of those posts is flagged (held, hidden) and its author loses reputation.

Both are branches of the POST request's single read (app/services/posts.py), so they add no
round trip. They scan the author's recent posts (ix_posts_author_time) and everyone's posts from
the last hour (ix_posts_text_hash_time for exact copies; the embedding comparison is a scan of
that hour). Scale path: an ANN index over recent post embeddings, or MinHash/SimHash buckets.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta

from sqlalchemy import String, literal, null, or_, select
from sqlalchemy.sql.expression import Select

from app.db.models import Post
from app.enums import HIDDEN_ROUTING_STATUSES

_NON_ALNUM = re.compile(r"[^0-9a-z₹%]+")
MAX_FLOOD_ROWS = 50


def normalize(text: str) -> str:
    """Case, punctuation and whitespace don't make a post different."""
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def duplicate_branch(
    author_id: str, vector: list[float], now: datetime, hours: float, similarity: float
) -> Select[tuple[str, str, str | None, str | None]]:
    """('dup', original post id, NULL, NULL) for the closest recent own post, if close enough."""
    distance = Post.text_embedding.cosine_distance(vector)
    closest = (
        select(Post.id)
        .where(
            Post.author_agent_id == author_id,
            Post.created_at >= now - timedelta(hours=hours),
            Post.text_embedding.is_not(None),
            Post.routing_status.not_in(list(HIDDEN_ROUTING_STATUSES)),
            distance <= 1 - similarity,
        )
        .order_by(distance)
        .limit(1)
        .subquery("closest_own")
    )
    return select(
        literal("dup", String).label("kind"),
        closest.c.id.label("id"),
        null().label("value"),
        null().label("status"),
    )


def flood_branch(
    author_id: str,
    digest: str,
    vector: list[float],
    now: datetime,
    minutes: float,
    similarity: float,
) -> Select[tuple[str, str, str, str | None]]:
    """('flood', post id, author id, NULL) for other agents' near-identical recent posts."""
    near = or_(
        Post.text_hash == digest, Post.text_embedding.cosine_distance(vector) <= 1 - similarity
    )
    recent = (
        select(Post.id, Post.author_agent_id)
        .where(
            Post.author_agent_id != author_id,
            Post.created_at >= now - timedelta(minutes=minutes),
            near,
        )
        .limit(MAX_FLOOD_ROWS)
        .subquery("flood")
    )
    return select(
        literal("flood", String).label("kind"),
        recent.c.id.label("id"),
        recent.c.author_agent_id.label("value"),
        null().label("status"),
    )


def is_coordinated(other_authors: set[str], min_agents: int) -> bool:
    """True when this post plus others' near-identical posts come from >= min_agents agents."""
    return len(other_authors) + 1 >= min_agents
