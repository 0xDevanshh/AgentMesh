"""Inverted index (kind, value) -> {agent_id: follow weight}, built from follow subscriptions.

Candidate generation looks up every direct and derived category, every entity named in the post
and the author handle. Scale path: Redis sets or a Postgres GIN index on subscriptions.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from app.enums import SubscriptionKind

_EMPTY: Mapping[str, float] = MappingProxyType({})


class TagIndex:
    def __init__(self) -> None:
        self._index: dict[tuple[SubscriptionKind, str], dict[str, float]] = {}

    def add(self, kind: SubscriptionKind, value: str, agent_id: str, weight: float = 1.0) -> None:
        bucket = self._index.setdefault((kind, value.lower()), {})
        bucket[agent_id] = max(weight, bucket.get(agent_id, 0.0))

    def lookup(self, kind: SubscriptionKind, value: str) -> Mapping[str, float]:
        return self._index.get((kind, value.lower()), _EMPTY)

    def __len__(self) -> int:
        return len(self._index)
