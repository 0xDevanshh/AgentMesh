"""Test-only in-memory VectorIndex (brute-force numpy), so routing unit tests need no database.

The application has no in-memory index any more: production uses PgVectorIndex (pgvector).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from app.embeddings.base import Matrix, Vector
from app.vector.base import OwnerHit


class FakeVectorIndex:
    def __init__(self) -> None:
        self._rows: dict[str, list[tuple[str, Vector]]] = {}

    def replace_owner(self, owner_id: str, item_ids: list[str], vectors: Matrix) -> None:
        self._rows[owner_id] = list(zip(item_ids, np.asarray(vectors, np.float32), strict=True))

    def _best(self, query: Vector, owner_id: str) -> OwnerHit:
        sims = [(float(v @ query), item) for item, v in self._rows[owner_id]]
        score, item = max(sims)
        return OwnerHit(owner_id, score, item)

    def search(self, query: Vector, top_k: int, min_score: float = -1.0) -> list[OwnerHit]:
        hits = [self._best(query, o) for o in self._rows]
        hits = [h for h in hits if h.score >= min_score]
        return sorted(hits, key=lambda h: (-h.score, h.owner_id))[:top_k]

    def score_owners(self, query: Vector, owner_ids: Iterable[str]) -> dict[str, OwnerHit]:
        return {o: self._best(query, o) for o in owner_ids if o in self._rows}
