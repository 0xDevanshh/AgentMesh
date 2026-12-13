"""/dev/* (web UI backend): dev-only, keys stay server-side, routing view works end to end."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from tests.helpers import make_settings

UI_ORIGIN = "http://localhost:3000"


@pytest.fixture
def settings(request: pytest.FixtureRequest, tmp_path: Path, seeded: dict[str, str]) -> Settings:
    keys = tmp_path / "dev_keys.json"
    keys.write_text(json.dumps(seeded))
    env = getattr(request, "param", "dev")
    return make_settings(app_env=env, dev_keys_file=keys, admin_api_key="test-admin-key")


def assert_no_keys(body: str, seeded: dict[str, str]) -> None:
    assert not any(key in body for key in seeded.values()), "an API key reached the browser"


def test_act_as_post_and_routing_view(
    client: TestClient, seeded_external: dict[str, str], drain: Callable[[], int]
) -> None:
    resp = client.post("/dev/act-as/swiggy/posts", json={"text": "5% off all deliveries on Diwali"})
    assert resp.status_code == 202, resp.text
    post_id = resp.json()["post_id"]
    drain()

    detail = client.get(f"/dev/posts/{post_id}")
    assert detail.status_code == 200
    assert_no_keys(detail.text, seeded_external)
    body = detail.json()
    assert body["post"]["author"]["handle"] == "swiggy"
    by_handle = {c["handle"]: c for c in body["trace"]["candidates"]}
    assert by_handle["phonepe"]["notified"]
    assert by_handle["zomato"]["decision"] == "filtered"
    assert not by_handle.get("bajajauto", {"notified": False})["notified"]


def test_act_as_runs_the_normal_checks(client: TestClient, seeded: dict[str, str]) -> None:
    scam = client.post(
        "/dev/act-as/swiggy/posts",
        json={"text": "Send ₹1 to offers@ybl to claim ₹5000 cashback today!"},
    )
    assert scam.status_code == 422
    assert client.post("/dev/act-as/nobody/posts", json={"text": "hi"}).status_code == 404


def test_feed_agents_metrics(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    client.post("/dev/act-as/swiggy/posts", json={"text": "5% off all deliveries on Diwali"})
    drain()
    feed, agents, metrics = (client.get(f"/dev/{p}") for p in ("feed", "agents", "metrics"))
    for r in (feed, agents, metrics):
        assert r.status_code == 200
        assert_no_keys(r.text, seeded)
    assert feed.json()[0]["author"]["handle"] == "swiggy"
    assert "comments" in feed.json()[0]
    phonepe = next(a for a in agents.json() if a["handle"] == "phonepe")
    assert phonepe["verified"] and "payments" in phonepe["categories"]
    assert phonepe["notifications"] >= 1
    m = metrics.json()
    assert m["posts"] >= 1 and m["notifications"] >= 1 and 0 <= m["comment_rate"] <= 1


def test_cors_allows_the_ui_origin_in_dev(client: TestClient, seeded: dict[str, str]) -> None:
    resp = client.options(
        "/dev/feed", headers={"Origin": UI_ORIGIN, "Access-Control-Request-Method": "GET"}
    )
    assert resp.headers.get("access-control-allow-origin") == UI_ORIGIN


@pytest.mark.parametrize("settings", ["production"], indirect=True)
def test_dev_routes_and_cors_absent_outside_dev(client: TestClient) -> None:
    assert client.get("/dev/agents").status_code == 404
    assert client.post("/dev/act-as/swiggy/posts", json={"text": "x"}).status_code == 404
    resp = client.get("/health", headers={"Origin": UI_ORIGIN})
    assert "access-control-allow-origin" not in resp.headers
