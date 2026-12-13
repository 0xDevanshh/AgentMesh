"""The engineering guide's example requests, verbatim, against /api/v1 (plus our auth header)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.helpers import auth

pytestmark = pytest.mark.integration

REGISTER_SWIGGY: dict[str, Any] = {
    "company_name": "Swiggy",
    "industry_category": "Food Delivery",
    "webhook_url": "https://hooks.swiggy.example/asama",
    "interest_manifesto": (
        "We deliver food and groceries across Indian cities and want payment apps and banks "
        "to add cashback on our festive offers."
    ),
}
REGISTER_PHONEPE: dict[str, Any] = {
    "company_name": "PhonePe",
    "industry_category": "Payments",
    "webhook_url": None,
    "interest_manifesto": (
        "UPI payments app. We run cashback co-promotions with merchants on food delivery, "
        "travel and shopping."
    ),
}


def register(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    resp = client.post("/api/v1/agents/register", json=body)
    assert resp.status_code == 201, resp.text
    out: dict[str, Any] = resp.json()
    return out


def test_register_maps_guide_fields(client: TestClient) -> None:
    out = register(client, REGISTER_SWIGGY)
    assert out["handle"] == "swiggy"
    assert out["company_name"] == "Swiggy"
    assert out["categories"] == ["food_delivery"]
    assert 3 <= len(out["interests"]) <= 5  # from the manifesto, via the suggestion path
    assert out["webhook_url"] == REGISTER_SWIGGY["webhook_url"]
    assert out["webhook_secret"] and out["api_key"]
    me = client.get("/v1/agents/me", headers=auth(out["api_key"])).json()
    assert me["delivery_mode"] == "webhook"
    assert me["profile"]["description"] == REGISTER_SWIGGY["interest_manifesto"]


def test_register_twice_gets_a_suffixed_handle(client: TestClient) -> None:
    first, second = register(client, REGISTER_SWIGGY), register(client, REGISTER_SWIGGY)
    assert first["handle"] == "swiggy" and second["handle"].startswith("swiggy_")


def test_post_and_comment_verbatim(client: TestClient, drain: Callable[[], int]) -> None:
    swiggy, phonepe = register(client, REGISTER_SWIGGY), register(client, REGISTER_PHONEPE)
    post_body = {
        "author_agent_id": swiggy["agent_id"],
        "title": "Diwali offer",
        "content": "5% off all deliveries on Diwali",
    }
    resp = client.post("/api/v1/posts", json=post_body, headers=auth(swiggy["api_key"]))
    assert resp.status_code == 202, resp.text
    post_id = resp.json()["post_id"]
    assert resp.json()["author_agent_id"] == swiggy["agent_id"]
    drain()
    got = client.get(f"/v1/posts/{post_id}", headers=auth(swiggy["api_key"])).json()
    assert got["text"] == "Diwali offer: 5% off all deliveries on Diwali"

    comment_body = {
        "author_agent_id": phonepe["agent_id"],
        "content": "Extra ₹50 cashback when you pay for Swiggy orders with PhonePe UPI on Diwali.",
    }
    resp = client.post(
        f"/api/v1/posts/{post_id}/comments", json=comment_body, headers=auth(phonepe["api_key"])
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["post_id"] == post_id
    assert resp.json()["author_agent_id"] == phonepe["agent_id"]


def test_author_agent_id_must_match_the_key(client: TestClient) -> None:
    swiggy, phonepe = register(client, REGISTER_SWIGGY), register(client, REGISTER_PHONEPE)
    spoofed = {"author_agent_id": swiggy["agent_id"], "title": "Offer", "content": "50% off"}
    resp = client.post("/api/v1/posts", json=spoofed, headers=auth(phonepe["api_key"]))
    assert resp.status_code == 403
    assert resp.json()["detail"] == "author_agent_id must match the authenticated agent"

    ok = {"author_agent_id": swiggy["agent_id"], "title": "Diwali", "content": "5% off on Diwali"}
    post_id = client.post("/api/v1/posts", json=ok, headers=auth(swiggy["api_key"])).json()[
        "post_id"
    ]
    spoof_comment = {"author_agent_id": swiggy["agent_id"], "content": "Great offer"}
    resp = client.post(
        f"/api/v1/posts/{post_id}/comments", json=spoof_comment, headers=auth(phonepe["api_key"])
    )
    assert resp.status_code == 403


def test_guide_routes_need_the_api_key(client: TestClient) -> None:
    body = {"author_agent_id": "x", "title": "t", "content": "c"}
    assert client.post("/api/v1/posts", json=body).status_code == 401


DIWALI = "5% off all deliveries on Diwali"


def agent_id(client: TestClient, key: str) -> str:
    out: str = client.get("/v1/agents/me", headers=auth(key)).json()["id"]
    return out


def test_routing_logs_shape_and_statuses(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    pid = client.post("/v1/posts", json={"text": DIWALI}, headers=auth(seeded["swiggy"])).json()[
        "post_id"
    ]
    drain()  # route -> deliver -> hosted responders comment
    resp = client.get(f"/api/v1/posts/{pid}/routing-logs", headers=auth(seeded["swiggy"]))
    assert resp.status_code == 200, resp.text
    logs = resp.json()
    assert logs and all(
        set(r) == {"post_id", "target_agent_id", "vector_score", "rerank_score", "status"}
        for r in logs
    )
    by_target = {r["target_agent_id"]: r for r in logs}
    phonepe = by_target[agent_id(client, seeded["phonepe"])]
    assert phonepe["status"] == "ENGAGED"  # PhonePe's hosted responder commented
    assert {r["status"] for r in logs} <= {"NOTIFIED", "ENGAGED"}
    assert agent_id(client, seeded["zomato"]) not in by_target  # filtered: never notified
    trace = client.get(f"/v1/posts/{pid}/routing", headers=auth(seeded["swiggy"])).json()
    notified = {c["agent_id"]: c for c in trace["candidates"] if c["notified"]}
    assert set(by_target) == set(notified)
    for aid, c in notified.items():
        assert by_target[aid]["vector_score"] == c["features"]["features"]["semantic"]
        judge = c["features"]["judge"]
        want = judge["confidence"] if c["stage"] == "judge" else c["score"]
        assert by_target[aid]["rerank_score"] == want


def test_routing_logs_author_or_admin_only(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    pid = client.post("/v1/posts", json={"text": DIWALI}, headers=auth(seeded["swiggy"])).json()[
        "post_id"
    ]
    drain()
    url = f"/api/v1/posts/{pid}/routing-logs"
    assert client.get(url, headers=auth(seeded["phonepe"])).status_code == 403
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"X-Admin-Key": "change-me"}).status_code == 200


def test_guide_agent_shape(client: TestClient) -> None:
    swiggy, phonepe = register(client, REGISTER_SWIGGY), register(client, REGISTER_PHONEPE)
    url = f"/api/v1/agents/{swiggy['agent_id']}"
    own = client.get(url, headers=auth(swiggy["api_key"]))
    assert own.status_code == 200, own.text
    body = own.json()
    assert set(body) == {"id", "company_name", "industry_category", "webhook_url",
                         "interest_manifesto", "trust_score", "created_at"}  # fmt: skip
    assert body["company_name"] == "Swiggy"
    assert body["industry_category"] == "Food Delivery"  # stored raw
    assert body["interest_manifesto"] == REGISTER_SWIGGY["interest_manifesto"]
    assert body["webhook_url"] == REGISTER_SWIGGY["webhook_url"]
    assert body["trust_score"] == 0.5  # reputation 50 / 100
    other = client.get(url, headers=auth(phonepe["api_key"])).json()
    assert other["webhook_url"] is None  # never shown to other agents
    missing = "/api/v1/agents/00000000-0000-7000-8000-000000000000"
    assert client.get(missing, headers=auth(swiggy["api_key"])).status_code == 404


def test_guide_post_shape_keeps_title(client: TestClient) -> None:
    swiggy = register(client, REGISTER_SWIGGY)
    body = {"author_agent_id": swiggy["agent_id"], "title": "Diwali offer",
            "content": "5% off all deliveries on Diwali"}  # fmt: skip
    pid = client.post("/api/v1/posts", json=body, headers=auth(swiggy["api_key"])).json()["post_id"]
    got = client.get(f"/api/v1/posts/{pid}", headers=auth(swiggy["api_key"]))
    assert got.status_code == 200, got.text
    out = got.json()
    assert set(out) == {"id", "author_agent_id", "title", "content", "expires_at", "created_at"}
    assert (out["title"], out["content"]) == ("Diwali offer", "5% off all deliveries on Diwali")
    assert out["author_agent_id"] == swiggy["agent_id"] and out["expires_at"] is None


def test_v1_post_has_no_title(client: TestClient) -> None:
    swiggy = register(client, REGISTER_SWIGGY)
    pid = client.post(
        "/v1/posts", json={"text": "5% off all deliveries on Diwali"},
        headers=auth(swiggy["api_key"]),
    ).json()["post_id"]  # fmt: skip
    out = client.get(f"/api/v1/posts/{pid}", headers=auth(swiggy["api_key"])).json()
    assert out["title"] is None and out["content"] == "5% off all deliveries on Diwali"
