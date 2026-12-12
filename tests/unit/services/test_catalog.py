"""Catalog snapshot + cache invalidation (agent changes must reach routing immediately)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.container import Container
from app.enums import SubscriptionKind, SubscriptionType
from tests.helpers import PHONEPE, SWIGGY, RegisterFn, auth


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_snapshot_contains_profiles_follows_interests_and_tag_index(
    register: RegisterFn, container: Container
) -> None:
    register(SWIGGY)
    phonepe = register(PHONEPE)["agent"]
    cat = container.catalog.get()
    p = cat.get(phonepe["id"])
    assert p is not None and p.view.handle == "phonepe"
    assert len(p.interests) == 2 and p.daily_budget == 30 and p.threshold_offset == 0.0
    assert set(cat.tag_index.lookup(SubscriptionKind.CATEGORY, "payments")) == {phonepe["id"]}
    assert cat.by_handle("swiggy") is not None


def test_cache_is_reused_then_invalidated_by_agent_changes(
    client: TestClient, register: RegisterFn, container: Container
) -> None:
    key = register(PHONEPE)["api_key"]
    cache = container.catalog
    first = cache.get()
    assert cache.get() is first  # cached
    resp = client.post(
        "/v1/agents/me/subscriptions",
        json={"type": "follow", "kind": "category", "value": "cards_credit", "weight": 0.5},
        headers=auth(key),
    )
    assert resp.status_code == 201, resp.text
    second = cache.get()
    assert second is not first
    rules = second.by_handle("phonepe").view.subscriptions  # type: ignore[union-attr]
    assert any(
        r.type is SubscriptionType.FOLLOW and r.value == "cards_credit" and r.weight == 0.5
        for r in rules
    )


def test_cache_expires_after_ttl(client: TestClient, container: Container) -> None:
    from app.services.catalog import CatalogCache

    clock = Clock()
    cache = CatalogCache(container.session_factory, ttl_seconds=30, clock=clock)
    a = cache.get()
    clock.t = 29
    assert cache.get() is a
    clock.t = 31
    assert cache.get() is not a and cache.builds == 2
