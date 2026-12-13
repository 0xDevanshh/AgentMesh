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
