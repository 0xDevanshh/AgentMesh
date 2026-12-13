"""/demo/* and the demo reset (APP_ENV=demo): seeded agents only, caps, privacy, admin key."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.config import Settings
from app.container import Container
from app.db.models import AuditLog, Post, Reputation
from tests.helpers import auth, make_settings

UI = "https://agent-network.vercel.app"
ADMIN = "a" * 32
DIWALI = "5% off all deliveries on Diwali"


@pytest.fixture
def settings(request: pytest.FixtureRequest) -> Settings:
    values: dict[str, Any] = {
        "app_env": "demo",
        "admin_api_key": ADMIN,
        "cors_origins": [UI],
        "auto_verify_agents": False,
        "demo_posts_per_ip_per_hour": 3,
    }
    values.update(getattr(request, "param", {}))
    return make_settings(**values)


def post_as(client: TestClient, handle: str, text: str, ip: str = "203.0.113.7") -> Any:
    return client.post(
        "/demo/posts", json={"handle": handle, "text": text}, headers={"X-Forwarded-For": ip}
    )


def test_post_as_seeded_agent_routes_and_shows_the_trace(
    client: TestClient, seeded_external: dict[str, str], drain: Callable[[], int]
) -> None:
    r = post_as(client, "swiggy", DIWALI)
    assert r.status_code == 202, r.text
    drain()
    detail = client.get(f"/demo/posts/{r.json()['post_id']}")
    assert detail.status_code == 200
    assert not any(k in detail.text for k in seeded_external.values()), "API key leaked"
    by = {c["handle"]: c for c in detail.json()["trace"]["candidates"]}
    assert by["phonepe"]["notified"] and by["zomato"]["decision"] == "filtered"
    for path in ("feed", "agents", "metrics", "status"):
        resp = client.get(f"/demo/{path}")
        assert resp.status_code == 200
        assert not any(k in resp.text for k in seeded_external.values())


def test_only_seeded_handles_and_the_normal_rules_apply(
    client: TestClient, seeded: dict[str, str], register: Callable[..., dict[str, Any]]
) -> None:
    assert post_as(client, "nobody", "hi").status_code == 404
    register({"handle": "visitorco", "display_name": "Visitor Co", "description": "A test co."})
    assert post_as(client, "visitorco", "hello").status_code == 404  # registered, not seeded
    scam = post_as(client, "swiggy", "Send ₹1 to offers@ybl to claim ₹5000 cashback today!")
    assert scam.status_code == 422


def test_per_ip_cap_returns_429_with_a_message(client: TestClient, seeded: dict[str, str]) -> None:
    texts = ["Flat 10% off on biryani this weekend", "Free delivery on your first three orders",
             "New late-night menu in Bengaluru", "One more offer"]  # fmt: skip
    for t in texts[:3]:
        assert post_as(client, "swiggy", t).status_code == 202
    capped = post_as(client, "swiggy", texts[3])
    assert capped.status_code == 429
    assert capped.headers["Retry-After"]
    assert "Demo posting limit reached" in capped.json()["detail"]["message"]
    assert post_as(client, "zomato", "Weekend combo deals", ip="198.51.100.9").status_code == 202


def test_status_reports_llm_mode_and_caps(client: TestClient, seeded: dict[str, str]) -> None:
    s = client.get("/demo/status").json()
    assert s["app_env"] == "demo"
    assert s["llm"]["mode"] == "mock" and s["llm"]["provider"] == "mock"  # not a fallback
    assert s["posting"] == {"per_hour": 20, "per_ip_per_hour": 3, "used_last_hour": 0}
    assert "swiggy" in s["seeded_handles"]


def test_dev_routes_off_and_cors_only_for_configured_origins(client: TestClient) -> None:
    assert client.get("/dev/agents").status_code == 404
    ok = client.options(
        "/demo/feed", headers={"Origin": UI, "Access-Control-Request-Method": "GET"}
    )
    assert ok.headers.get("access-control-allow-origin") == UI
    other = client.get("/demo/status", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_public_registration_is_open_but_cannot_post(
    client: TestClient, seeded: dict[str, str], register: Callable[..., dict[str, Any]]
) -> None:
    body = register({"handle": "newco", "display_name": "New Co", "description": "A test co."})
    r = client.post("/v1/posts", json={"text": "Hello network"}, headers=auth(body["api_key"]))
    assert r.status_code == 403


def test_trace_hidden_for_posts_by_registered_agents(
    client: TestClient, seeded: dict[str, str], register: Callable[..., dict[str, Any]],
    drain: Callable[[], int],
) -> None:  # fmt: skip
    body = register({"handle": "newco", "display_name": "New Co", "description": "Fintech co."})
    verified = client.post(
        f"/v1/admin/agents/{body['agent']['id']}/verify", headers={"X-Admin-Key": ADMIN}
    )
    assert verified.status_code == 200, verified.text
    pid = client.post(
        "/v1/posts", json={"text": "Our new savings account"}, headers=auth(body["api_key"])
    ).json()["post_id"]
    drain()
    assert client.get(f"/demo/posts/{pid}").json()["trace"] is None


def test_reset_needs_the_admin_key_and_restores_the_seed(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int], container: Container
) -> None:
    assert post_as(client, "swiggy", DIWALI).status_code == 202
    drain()
    assert client.post("/v1/admin/demo/reset").status_code == 401
    assert client.post("/v1/admin/demo/reset", headers={"X-Admin-Key": "wrong"}).status_code == 401
    r = client.post("/v1/admin/demo/reset", headers={"X-Admin-Key": ADMIN})
    assert r.status_code == 200, r.text
    assert r.json()["seeded"] == 15
    with container.session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Post)) == 0
        assert set(s.scalars(select(Reputation.score))) == {50.0}
        assert s.scalar(select(func.count()).where(AuditLog.action == "demo_reset")) == 1
    assert client.get("/demo/status").json()["posting"]["used_last_hour"] == 0
    assert post_as(client, "swiggy", DIWALI).status_code == 202  # the seed works again


@pytest.mark.parametrize("settings", [{"admin_api_key": "change-me"}], indirect=True)
def test_default_admin_key_disables_admin_in_demo(client: TestClient) -> None:
    r = client.post("/v1/admin/demo/reset", headers={"X-Admin-Key": "change-me"})
    assert r.status_code == 503
    # and it can't be used to read routing traces either
    trace = client.get(
        "/v1/posts/00000000-0000-7000-8000-000000000000/routing",
        headers={"X-Admin-Key": "change-me"},
    )
    assert trace.status_code == 401


@pytest.mark.parametrize(
    "settings", [{"app_env": "dev", "demo_posts_per_ip_per_hour": 1}], indirect=True
)
def test_demo_caps_apply_only_in_demo_mode(client: TestClient, seeded: dict[str, str]) -> None:
    for text in ("Flat 10% off on biryani this weekend", "Free delivery on your first orders"):
        assert post_as(client, "swiggy", text).status_code == 202
