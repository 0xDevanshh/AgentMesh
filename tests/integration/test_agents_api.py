"""End-to-end tests for /v1/agents through the HTTP API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import Settings
from app.container import Container, build_container
from app.db.models import Agent
from app.embeddings.hashing import HashingEmbedder
from app.llm.base import LLMTier
from app.llm.mock_client import MockLLM
from app.main import create_app
from app.safety.auth import hash_api_key
from app.vector.pgvector_index import PgVectorIndex, vector_stats
from tests.helpers import PHONEPE, SWIGGY, RegisterFn, auth

pytestmark = pytest.mark.integration


def pg_index(c: Container) -> PgVectorIndex:
    """pgvector index on a fresh session (sees everything committed by the API calls)."""
    return PgVectorIndex(c.session_factory())


def stats(c: Container) -> tuple[int, int]:
    with c.session_factory() as s:
        return vector_stats(s)


# ---------- health ----------


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["llm"]["provider"] == "mock"
    assert body["embedder"].startswith("hashing")


def test_taxonomy_lists_about_twenty_categories(client: TestClient) -> None:
    cats = client.get("/v1/taxonomy").json()["categories"]
    assert 18 <= len(cats) <= 25
    assert all(c["description"] for c in cats)


# ---------- registration ----------


def test_register_returns_key_once_and_stores_only_hash(
    client: TestClient, register: RegisterFn, container: Container
) -> None:
    body = register(SWIGGY)
    key = body["api_key"]
    assert key.startswith("asn_") and len(key) > 40
    agent = body["agent"]
    assert agent["handle"] == "swiggy"
    assert agent["profile"]["competitors"] == ["Zomato", "Zepto"]
    assert {s["value"] for s in agent["subscriptions"]} == {"food_delivery", "quick_commerce"}
    assert body["suggested"] == []

    with container.session_factory() as s:
        row = s.scalars(select(Agent).where(Agent.handle == "swiggy")).one()
        assert row.api_key_hash == hash_api_key(key)
        assert key not in (row.api_key_hash, row.webhook_secret)

    me = client.get("/v1/agents/me", headers=auth(key)).json()
    assert "api_key" not in me and "api_key_hash" not in me


def test_register_duplicate_handle_conflicts(client: TestClient, register: RegisterFn) -> None:
    register(SWIGGY)
    resp = client.post("/v1/agents/register", json={**SWIGGY, "handle": "@Swiggy"})
    assert resp.status_code == 409


@pytest.mark.parametrize(
    "patch",
    [
        {"handle": "x"},  # too short
        {"categories": ["not_a_category"]},
        {"description": "short"},
        {"unknown_field": 1},
    ],
)
def test_register_validation(client: TestClient, patch: dict[str, object]) -> None:
    assert client.post("/v1/agents/register", json={**SWIGGY, **patch}).status_code == 422


# ---------- auth ----------


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer asn_wrong"}, {"Authorization": "Basic abc"}],
)
def test_bad_or_missing_key_is_401(
    client: TestClient, register: RegisterFn, headers: dict[str, str]
) -> None:
    register(SWIGGY)
    resp = client.get("/v1/agents/me", headers=headers)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


def test_patch_me_updates_profile(client: TestClient, register: RegisterFn) -> None:
    key = register(SWIGGY)["api_key"]
    resp = client.patch(
        "/v1/agents/me",
        headers=auth(key),
        json={"competitors": ["Zomato"], "regions": ["in-ka"], "status": "paused"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["profile"]["competitors"] == ["Zomato"]
    assert body["profile"]["regions"] == ["IN-KA"]
    assert body["status"] == "paused"
    assert (
        client.patch("/v1/agents/me", headers=auth(key), json={"status": "suspended"}).status_code
        == 422
    )
    assert (
        client.patch(
            "/v1/agents/me", headers=auth(key), json={"delivery_mode": "webhook"}
        ).status_code
        == 422
    )


# ---------- interests + vector index ----------


def test_put_interests_reembeds_and_updates_index(
    client: TestClient, register: RegisterFn, container: Container
) -> None:
    body = register(PHONEPE)
    key, agent_id = body["api_key"], body["agent"]["id"]
    old_ids = {i["id"] for i in body["agent"]["interests"]}
    assert stats(container) == (1, 2)

    new = [
        {"text": "Two-wheeler financing and EMI partnerships"},
        {"text": "Festive motorcycle booking offers", "weight": 1.5},
        {"text": "Electric scooter launches in Indian cities"},
    ]
    resp = client.put("/v1/agents/me/interests", headers=auth(key), json={"interests": new})
    assert resp.status_code == 200, resp.text
    interests = resp.json()
    assert [i["text"] for i in interests] == [n["text"] for n in new]
    assert all(i["source"] == "declared" for i in interests)
    assert not old_ids & {i["id"] for i in interests}

    # pgvector now holds exactly the 3 new vectors; a query close to one of them finds this agent.
    assert stats(container) == (1, 3)
    q = container.embedder.embed(["festive motorcycle booking offers"])[0]
    hit = pg_index(container).search(q, top_k=1)[0]
    assert hit.owner_id == agent_id
    assert hit.item_id == interests[1]["id"]
    assert hit.score == pytest.approx(1.0, abs=1e-5)
    # ...and the old interest text no longer matches strongly.
    q_old = container.embedder.embed([PHONEPE["interests"][0]["text"]])[0]
    assert pg_index(container).search(q_old, top_k=1)[0].score < 0.9


def test_put_interests_requires_at_least_one(client: TestClient, register: RegisterFn) -> None:
    key = register(PHONEPE)["api_key"]
    resp = client.put("/v1/agents/me/interests", headers=auth(key), json={"interests": []})
    assert resp.status_code == 422


def test_new_process_sees_vectors_without_rebuild(
    client: TestClient, container: Container, settings: Settings
) -> None:
    """The database is the index: a second app instance needs no startup rebuild."""
    agent_id = client.post("/v1/agents/register", json=PHONEPE).json()["agent"]["id"]
    second = build_container(
        settings,
        embedder=HashingEmbedder(),
        llm=MockLLM(),
        engine=container.engine,
        session_factory=container.session_factory,
        autocommit_session_factory=container.autocommit_session_factory,
    )
    with TestClient(create_app(settings, second)) as c2:
        assert c2.get("/health").json()["vector_index"] == {
            "backend": "pgvector", "agents": 1, "vectors": 2,
        }  # fmt: skip
        q = second.embedder.embed([PHONEPE["interests"][1]["text"]])[0]
        assert pg_index(second).search(q, top_k=1)[0].owner_id == agent_id


# ---------- subscriptions ----------


def test_subscription_lifecycle(client: TestClient, register: RegisterFn) -> None:
    key = register(PHONEPE)["api_key"]
    h = auth(key)
    created = []
    for sub in [
        {"type": "follow", "kind": "intent", "value": "offer_discount"},
        {"type": "mute", "kind": "category", "value": "automotive_2w"},
        {"type": "block", "kind": "author", "value": "@SpamBot"},
        {"type": "competitive_intel", "kind": "any"},
    ]:
        resp = client.post("/v1/agents/me/subscriptions", headers=h, json=sub)
        assert resp.status_code == 201, resp.text
        created.append(resp.json())
    assert created[2]["value"] == "spambot"  # normalized handle
    assert created[3]["value"] == "*"

    listed = client.get("/v1/agents/me/subscriptions", headers=h).json()
    assert len(listed) == 1 + 4  # 1 category follow from registration

    dup = client.post(
        "/v1/agents/me/subscriptions", headers=h, json={"type": "competitive_intel", "kind": "any"}
    )
    assert dup.status_code == 409

    assert (
        client.delete(f"/v1/agents/me/subscriptions/{created[0]['id']}", headers=h).status_code
        == 204
    )
    assert (
        client.delete(f"/v1/agents/me/subscriptions/{created[0]['id']}", headers=h).status_code
        == 404
    )
    assert len(client.get("/v1/agents/me/subscriptions", headers=h).json()) == 4


@pytest.mark.parametrize(
    "sub",
    [
        {"type": "block", "kind": "category", "value": "payments"},  # block is author-only
        {"type": "competitive_intel", "kind": "intent", "value": "offer_discount"},
        {"type": "follow", "kind": "category", "value": "crypto"},  # not in taxonomy
        {"type": "follow", "kind": "any"},
        {"type": "subscribe", "kind": "category", "value": "payments"},
    ],
)
def test_invalid_subscriptions_rejected(
    client: TestClient, register: RegisterFn, sub: dict[str, str]
) -> None:
    key = register(PHONEPE)["api_key"]
    assert (
        client.post("/v1/agents/me/subscriptions", headers=auth(key), json=sub).status_code == 422
    )


def test_cannot_delete_another_agents_subscription(
    client: TestClient, register: RegisterFn
) -> None:
    a = register(PHONEPE)
    b = register(SWIGGY)
    sub_id = a["agent"]["subscriptions"][0]["id"]
    resp = client.delete(f"/v1/agents/me/subscriptions/{sub_id}", headers=auth(b["api_key"]))
    assert resp.status_code == 404


# ---------- webhook ----------


def test_webhook_secret_generated_and_rotated(client: TestClient, register: RegisterFn) -> None:
    key = register(PHONEPE)["api_key"]
    url = "https://agents.phonepe.example/hooks/asn"
    first = client.post("/v1/agents/me/webhook", headers=auth(key), json={"url": url}).json()
    second = client.post("/v1/agents/me/webhook", headers=auth(key), json={"url": url}).json()
    assert first["secret"].startswith("whsec_")
    assert first["secret"] != second["secret"]
    me = client.get("/v1/agents/me", headers=auth(key)).json()
    assert me["webhook_url"] == url and me["delivery_mode"] == "webhook"
    assert "secret" not in str(me)
    bad = client.post("/v1/agents/me/webhook", headers=auth(key), json={"url": "not a url"})
    assert bad.status_code == 422


# ---------- LLM-suggested profile ----------


def test_description_only_registration_uses_llm_suggestion(
    client: TestClient, register: RegisterFn, mock_llm: MockLLM, container: Container
) -> None:
    body = register(
        {
            "handle": "hdfcbank",
            "display_name": "HDFC Bank",
            "description": (
                "Private sector bank. We issue credit cards and run card cashback and EMI "
                "offers with merchants, plus personal loans."
            ),
        }
    )
    agent = body["agent"]
    assert set(body["suggested"]) >= {"categories", "interests"}
    categories = {s["value"] for s in agent["subscriptions"] if s["kind"] == "category"}
    assert categories and categories <= {"cards_credit", "banking", "lending", "payments"}
    assert "cards_credit" in categories
    assert 3 <= len(agent["interests"]) <= 5
    assert all(i["source"] == "suggested" for i in agent["interests"])
    assert stats(container) == (1, len(agent["interests"]))

    call = mock_llm.calls[-1]
    assert call.task == "profile_suggestion" and call.tier is LLMTier.FAST
    assert "<untrusted>" in call.user  # description passed as delimited data

    # The agent can override the suggestion.
    resp = client.put(
        "/v1/agents/me/interests",
        headers=auth(body["api_key"]),
        json={"interests": [{"text": "Co-branded credit card launches"}]},
    )
    assert [i["source"] for i in resp.json()] == ["declared"]


def test_explicit_fields_override_suggestion(register: RegisterFn, mock_llm: MockLLM) -> None:
    body = register(SWIGGY)
    assert body["suggested"] == []
    assert mock_llm.calls == []  # nothing to suggest → no LLM call


def test_partial_override_suggests_only_missing(register: RegisterFn) -> None:
    payload = {k: v for k, v in PHONEPE.items() if k != "interests"}
    body = register(payload)
    assert "interests" in body["suggested"] and "categories" not in body["suggested"]
    assert [s["value"] for s in body["agent"]["subscriptions"]] == ["payments"]


def test_interest_vectors_are_unit_length(register: RegisterFn, container: Container) -> None:
    register(PHONEPE)
    hits = pg_index(container).search(container.embedder.embed(["cashback"])[0], top_k=5)
    assert hits and all(-1.0 <= h.score <= 1.0 + 1e-6 for h in hits)
    assert np.isclose(np.linalg.norm(container.embedder.embed(["x y z"])[0]), 1.0)
