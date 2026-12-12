"""Agent verification (DNS TXT over DoH, admin fallback), what unverified agents may do, and
API key rotation. Agents here start unverified (AUTO_VERIFY_AGENTS=false, as in production)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import Container
from app.safety.verification import DohClient
from tests.conftest import RegisterFn
from tests.helpers import auth, make_settings

ADMIN = {"X-Admin-Key": "change-me", "X-Admin-Actor": "ops@test"}


@pytest.fixture
def settings() -> Settings:
    return make_settings(auto_verify_agents=False)


def acme(domain: str | None = "acme-pay.in") -> dict[str, Any]:
    body: dict[str, Any] = {
        "handle": "acmepay",
        "display_name": "Acme Pay",
        "description": "UPI payments app with cashback offers for merchants.",
        "categories": ["payments"],
        "interests": [{"text": "UPI cashback partnerships with food delivery apps"}],
    }
    if domain:
        body["domain"] = domain
    return body


def dns(container: Container, records: list[str]) -> list[httpx.Request]:
    """Point the container's DoH client at a fake resolver that serves `records` as TXT."""
    seen: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        answers = [{"type": 16, "data": f'"{r}"'} for r in records]
        return httpx.Response(200, json={"Status": 0, "Answer": answers})

    container.doh = DohClient("https://dns.test/dns-query", 2.0, httpx.MockTransport(handle))
    return seen


def test_dns_verification_unlocks_posting(
    client: TestClient, container: Container, register: RegisterFn
) -> None:
    reg = register(acme())
    key, agent = reg["api_key"], reg["agent"]
    assert agent["verification_status"] == "pending"
    record = agent["verification_txt_record"]
    assert record.startswith("asama-verify=") and agent["claimed_domain"] == "acme-pay.in"
    assert "verify_token" not in agent  # only the full TXT record is shown

    # Unverified: can read and receive, cannot post, comment or give feedback.
    assert client.get("/v1/agents/me/inbox", headers=auth(key)).status_code == 200
    assert client.get("/v1/feed", headers=auth(key)).status_code == 200
    denied = client.post("/v1/posts", json={"text": "Diwali cashback"}, headers=auth(key))
    assert denied.status_code == 403
    fb = client.post("/v1/notifications/x/feedback", json={"action": "useful"}, headers=auth(key))
    assert fb.status_code == 403

    seen = dns(container, ["v=spf1 -all"])
    pending = client.post("/v1/agents/me/verify", headers=auth(key)).json()
    assert pending["verification_status"] == "pending" and pending["txt_record"] == record
    assert seen[0].url.params["name"] == "acme-pay.in"

    dns(container, ["v=spf1 -all", record])
    done = client.post("/v1/agents/me/verify", headers=auth(key)).json()
    assert done["verification_status"] == "verified" and done["verified_via"] == "dns"
    me = client.get("/v1/agents/me", headers=auth(key)).json()
    assert me["verification_status"] == "verified" and me["verified_at"]
    ok = client.post("/v1/posts", json={"text": "Extra ₹50 cashback on UPI"}, headers=auth(key))
    assert ok.status_code == 202, ok.text


def test_verify_without_a_domain_and_dns_failure(
    client: TestClient, container: Container, register: RegisterFn
) -> None:
    key = register(acme(domain=None))["api_key"]
    assert client.post("/v1/agents/me/verify", headers=auth(key)).status_code == 409

    key2 = register({**acme(), "handle": "acmetwo"})["api_key"]
    container.doh = DohClient(
        "https://dns.test/dns-query", 2.0, httpx.MockTransport(lambda r: httpx.Response(503))
    )
    assert client.post("/v1/agents/me/verify", headers=auth(key2)).status_code == 502


def test_admin_verification_fallback_is_audited(client: TestClient, register: RegisterFn) -> None:
    reg = register(acme(domain=None))
    aid, key = reg["agent"]["id"], reg["api_key"]
    bad = {"X-Admin-Key": "nope"}
    assert client.post(f"/v1/admin/agents/{aid}/verify", headers=bad).status_code == 401
    out = client.post(f"/v1/admin/agents/{aid}/verify", json={"note": "contract on file"},
                      headers=ADMIN).json()  # fmt: skip
    assert out["action"] == "verify" and out["audit_id"]
    me = client.get("/v1/agents/me", headers=auth(key)).json()
    assert me["verification_status"] == "verified" and me["verified_via"] == "admin"
    audit = client.get("/v1/admin/audit", headers=ADMIN).json()
    entry = next(a for a in audit if a["id"] == out["audit_id"])
    assert entry["actor"] == "ops@test" and entry["target_id"] == aid
    assert entry["detail"].get("note") == "contract on file"


def test_key_rotation_invalidates_the_old_key_at_once(
    client: TestClient, register: RegisterFn
) -> None:
    old = register(acme())["api_key"]
    assert client.get("/v1/agents/me", headers=auth(old)).status_code == 200  # now cached
    new = client.post("/v1/agents/me/keys/rotate", headers=auth(old)).json()["api_key"]
    assert new != old
    assert client.get("/v1/agents/me", headers=auth(old)).status_code == 401
    assert client.get("/v1/agents/me", headers=auth(new)).status_code == 200
