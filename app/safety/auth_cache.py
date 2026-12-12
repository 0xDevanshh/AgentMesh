"""In-memory API-key-hash -> principal cache (60 s TTL), so authenticated requests usually cost no
database round trip.

Correctness: any agent change made through this process (`AgentService` changes, seeding key
rotation) clears the cache at once. Changes made by another process (suspension, key rotation)
take effect within the TTL. Production: the same cache with invalidation via LISTEN/NOTIFY or a
Redis pub/sub channel (DESIGN.md §8).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.enums import AgentStatus


@dataclass(frozen=True)
class Principal:
    """What request handlers need to know about the caller, without loading the full agent."""

    agent_id: str
    handle: str
    status: AgentStatus
    verified_org: bool
    reputation: float = 50.0  # within the cache TTL; scales rate limits
    domain: str | None = None  # the verified company domain (links to it are allowed)
    org: str | None = None  # org_id, or the handle when the agent has none


class AuthCache:
    def __init__(
        self,
        ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        max_entries: int = 10_000,
    ) -> None:
        self._ttl = ttl_seconds
        self._clock = clock
        self._max = max_entries
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, Principal]] = {}

    def get(self, key_hash: str) -> Principal | None:
        with self._lock:
            hit = self._entries.get(key_hash)
            if hit is None:
                return None
            expires, principal = hit
            if self._clock() >= expires:
                del self._entries[key_hash]
                return None
            return principal

    def put(self, key_hash: str, principal: Principal) -> None:
        with self._lock:
            if len(self._entries) >= self._max:
                self._entries.clear()  # crude bound; a hot set refills within one TTL
            self._entries[key_hash] = (self._clock() + self._ttl, principal)

    def drop(self, key_hash: str) -> None:
        """Forget one key at once (key rotation: the old key must stop working immediately)."""
        with self._lock:
            self._entries.pop(key_hash, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
