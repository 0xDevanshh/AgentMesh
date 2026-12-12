"""AuthCache: TTL expiry, clear, size bound (pure, no DB)."""

from __future__ import annotations

from app.enums import AgentStatus
from app.safety.auth_cache import AuthCache, Principal


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def principal(n: int = 1) -> Principal:
    return Principal(f"a{n}", f"agent{n}", AgentStatus.ACTIVE, verified_org=True)


def test_hit_until_ttl_then_miss() -> None:
    clock = Clock()
    cache = AuthCache(ttl_seconds=60, clock=clock)
    cache.put("h", principal())
    clock.now += 59.9
    assert cache.get("h") == principal()
    clock.now += 0.1
    assert cache.get("h") is None
    assert len(cache) == 0  # expired entries are dropped on read


def test_clear_forgets_everything() -> None:
    cache = AuthCache()
    cache.put("h1", principal(1))
    cache.put("h2", principal(2))
    cache.clear()
    assert cache.get("h1") is None and cache.get("h2") is None


def test_size_bound_resets_instead_of_growing() -> None:
    cache = AuthCache(max_entries=2)
    for n in range(3):
        cache.put(f"h{n}", principal(n))
    assert len(cache) == 1 and cache.get("h2") == principal(2)


def test_zero_ttl_disables_caching() -> None:
    cache = AuthCache(ttl_seconds=0)
    cache.put("h", principal())
    assert cache.get("h") is None
