"""VectorIndex protocol: per-owner multi-vector search with max-over-vectors similarity.

The database is the source of truth for vectors (agent_interests.embedding, pgvector), so the
protocol is read-only: writers just insert/delete interest rows. Routing (a pure stage) depends on
this protocol only; the implementation is bound to a DB session by the pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from app.embeddings.base import Vector


@dataclass(frozen=True)
class OwnerHit:
    """Best match for one owner (agent): similarity = max over the owner's vectors."""

    owner_id: str
    score: float  # cosine similarity
    item_id: str  # the interest that produced the max


class VectorIndex(Protocol):
    def search(self, query: Vector, top_k: int, min_score: float = -1.0) -> list[OwnerHit]:
        """Top-k owners by max cosine similarity (descending), owners below min_score omitted."""
        ...

    def score_owners(self, query: Vector, owner_ids: Iterable[str]) -> dict[str, OwnerHit]:
        """Exact max-over-vectors similarity for specific owners (absent owners are omitted).

        Used for candidates that came from the tag index or a mention rather than from ANN.
        """
        ...
