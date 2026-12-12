"""Notification delivery end to end: webhooks (signed, retried, dead-lettered, replayed), SSRF
guard, pull inbox + ack, webhook test ping. Webhooks go to an in-memory receiver (no sockets)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.container import Container
from app.db.base import utcnow
from app.db.models import Agent, DeadLetter, Delivery, Job, Notification
from app.delivery.dispatcher import DELIVER_NOTIFICATIONS
from tests.helpers import auth
from tests.webhook_fakes import FakeReceiver, FakeResolver, Reply

pytestmark = pytest.mark.integration

HOOK = "https://hooks.phonepe.example/asama"
DIWALI = "5% off all deliveries on Diwali"


@pytest.fixture
def keys(seeded_external: dict[str, str]) -> dict[str, str]:
    return seeded_external


def set_hook(client: TestClient, key: str, url: str = HOOK) -> str:
    resp = client.post("/v1/agents/me/webhook", headers=auth(key), json={"url": url})
    assert resp.status_code == 200, resp.text
    secret: str = resp.json()["secret"]
    return secret


def post(client: TestClient, key: str, tag: str, text: str = DIWALI) -> str:
    resp = client.post(
        "/v1/posts",
        json={"text": text, "type": "offer"},
        headers={**auth(key), "Idempotency-Key": tag},
    )
    assert resp.status_code == 202, resp.text
    pid: str = resp.json()["post_id"]
    return pid


def notifications(container: Container, post_id: str) -> dict[str, Notification]:
    with container.session_factory() as s:
        rows = s.execute(
            select(Agent.handle, Notification)
            .join(Agent, Agent.id == Notification.agent_id)
            .where(Notification.post_id == post_id, Notification.kind == "post")
        ).all()
    return {h: n for h, n in rows}


def dead_letters(container: Container) -> list[DeadLetter]:
    with container.session_factory() as s:
        return list(s.scalars(select(DeadLetter).order_by(DeadLetter.id)))


# ---------- push ----------


def test_webhook_receives_signed_payload_and_inbox_agent_does_not(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    secret = set_hook(client, keys["phonepe"])
    pid = post(client, keys["swiggy"], "push-1")
    assert drain() == 4  # enrich (+ moderation) -> route -> deliver -> respond, one claim
    notes = notifications(container, pid)
    assert {"phonepe", "hdfcbank"} <= set(notes)

    (got,) = webhook_receiver.received  # only PhonePe has a webhook
    assert got.url == HOOK and got.verifies(secret)
    body = got.json
    assert got.notification_id == body["notification_id"] == notes["phonepe"].id
    assert body["post"] == {
        "id": pid,
        "author_handle": "swiggy",
        "author_display_name": "Swiggy",
        "text": DIWALI,
        "type": "offer",
        "created_at": body["post"]["created_at"],
    }
    assert "food_delivery" in body["enrichment"]["categories"] and body["enrichment"]["summary"]
    assert body["reason"].startswith("Payment-partner opportunity")
    assert body["suggested_angle"]
    assert body["comment_url"].endswith(f"/v1/posts/{pid}/comments")
    assert body["feedback_url"].endswith(f"/v1/notifications/{notes['phonepe'].id}/feedback")

    assert notes["phonepe"].status == "delivered" and notes["phonepe"].delivery_attempts == 1
    assert notes["hdfcbank"].status == "queued" and notes["hdfcbank"].delivery_attempts == 0


def test_payload_never_reveals_other_recipients(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])
    pid = post(client, keys["swiggy"], "privacy")
    drain()
    notes = notifications(container, pid)
    others = {h: n for h, n in notes.items() if h != "phonepe"}
    assert len(others) >= 1
    raw = webhook_receiver.received[0].body.decode()
    with container.session_factory() as s:
        ids = {h: s.scalar(select(Agent.id).where(Agent.handle == h)) for h in others}
    for handle, n in others.items():
        assert handle not in raw and n.id not in raw and str(ids[handle]) not in raw
    inbox = client.get("/v1/agents/me/inbox", headers=auth(keys["hdfcbank"])).json()
    item = next(i for i in inbox["items"] if i["post"]["id"] == pid)
    assert "phonepe" not in str(item) and set(item) >= {"notification_id", "post", "reason"}


def test_redelivery_is_a_no_op(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])
    pid = post(client, keys["swiggy"], "redeliver")
    drain()
    assert len(webhook_receiver.received) == 1
    with container.session_factory() as s:  # e.g. a crashed worker's job re-run
        container.jobs.enqueue(s, DELIVER_NOTIFICATIONS, {"post_id": pid}, subject_id=pid)
        s.commit()
    assert drain() == 2  # the re-run + its (idempotent, no-op) respond_hosted follow-up
    assert len(webhook_receiver.received) == 1  # already delivered: nothing re-sent


# ---------- retries / dead letters ----------


def test_retry_after_schedules_a_delayed_retry_job(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
) -> None:
    set_hook(client, keys["phonepe"])
    webhook_receiver.script(HOOK, Reply(503, {"Retry-After": "120"}), Reply(200))
    pid = post(client, keys["swiggy"], "retry-after")
    t0 = utcnow()
    # enrich, route, deliver, respond; the retry isn't due yet
    assert container.jobs.run_until_idle(include_delayed=False) == 4
    n = notifications(container, pid)["phonepe"]
    assert n.status == "queued" and n.delivery_attempts == 1 and n.last_delivery_error == "HTTP 503"
    with container.session_factory() as s:
        retry = s.scalars(
            select(Job).where(Job.type == DELIVER_NOTIFICATIONS, Job.status == "queued")
        ).one()
        attempt = s.scalars(select(Delivery).where(Delivery.notification_id == n.id)).one()
    assert retry.payload == {"post_id": pid, "notification_ids": [n.id]}
    assert t0 + timedelta(seconds=115) <= retry.run_after <= utcnow() + timedelta(seconds=125)
    assert attempt.status == "failed" and attempt.http_status == 503
    assert n.next_attempt_at == attempt.next_attempt_at

    container.jobs.notify()  # a wake-up must not run it early
    assert container.jobs.run_one() is False
    assert container.jobs.run_until_idle(include_delayed=True) == 1  # time passes
    n = notifications(container, pid)["phonepe"]
    assert n.status == "delivered" and n.delivery_attempts == 2
    assert len(webhook_receiver.received) == 2


def test_dead_letter_after_max_attempts_then_admin_replay(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])
    webhook_receiver.script(HOOK, Reply(500))
    pid = post(client, keys["swiggy"], "dlq")
    assert (
        drain() == 3 + 6
    )  # pipeline (incl. respond) + 6 delivery attempts (delayed retries run at once here)
    n = notifications(container, pid)["phonepe"]
    assert n.status == "failed" and n.delivery_attempts == 6
    assert len(webhook_receiver.for_url(HOOK)) == 6
    (dl,) = dead_letters(container)
    assert (dl.notification_id, dl.attempts, dl.last_http_status) == (n.id, 6, 500)
    with container.session_factory() as s:
        log = s.scalars(select(Delivery.status).where(Delivery.notification_id == n.id)).all()
    assert sorted(log) == ["dead_letter"] + ["failed"] * 5

    admin = {"X-Admin-Key": container.settings.admin_api_key}
    assert client.get("/v1/admin/dead-letters").status_code == 401
    listed = client.get("/v1/admin/dead-letters", headers=admin).json()
    assert [d["id"] for d in listed] == [dl.id]

    webhook_receiver.script(HOOK, Reply(200))
    resp = client.post(f"/v1/admin/dead-letters/{dl.id}/replay", headers=admin)
    assert resp.status_code == 200, resp.text
    assert resp.json()["notification_id"] == n.id
    assert drain() == 1
    n = notifications(container, pid)["phonepe"]
    assert n.status == "delivered" and n.delivery_attempts == 1
    assert client.post(f"/v1/admin/dead-letters/{dl.id}/replay", headers=admin).status_code == 409
    assert client.post("/v1/admin/dead-letters/nope/replay", headers=admin).status_code == 404
    assert client.get("/v1/admin/dead-letters", headers=admin).json() == []


def test_non_retryable_4xx_dead_letters_at_once(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])
    webhook_receiver.script(HOOK, Reply(404))
    pid = post(client, keys["swiggy"], "gone")
    assert drain() == 4
    n = notifications(container, pid)["phonepe"]
    assert n.status == "failed" and n.delivery_attempts == 1
    assert dead_letters(container)[0].last_http_status == 404


def test_ack_stops_pending_retries(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])
    webhook_receiver.script(HOOK, Reply(503))
    pid = post(client, keys["swiggy"], "ack-stops")
    container.jobs.run_until_idle(include_delayed=False)
    nid = notifications(container, pid)["phonepe"].id
    assert (
        client.post(f"/v1/notifications/{nid}/ack", headers=auth(keys["phonepe"])).status_code
        == 200
    )
    drain()  # the delayed retry runs, finds nothing queued
    assert len(webhook_receiver.received) == 1
    assert notifications(container, pid)["phonepe"].status == "acked"


# ---------- SSRF guard ----------


@pytest.mark.parametrize(
    "url",
    [
        "http://hooks.phonepe.example/x",
        "https://10.0.0.8/x",
        "https://localhost/x",
        "http://localhost:9000/hook",
        "https://169.254.169.254/x",
    ],
)
def test_unsafe_webhook_rejected_at_registration(
    client: TestClient, keys: dict[str, str], url: str
) -> None:
    resp = client.post("/v1/agents/me/webhook", headers=auth(keys["phonepe"]), json={"url": url})
    assert resp.status_code == 422, resp.text


def test_dev_flag_allows_localhost(
    client: TestClient, container: Container, keys: dict[str, str]
) -> None:
    container.webhooks.allow_local = True  # ALLOW_LOCAL_WEBHOOKS=true with APP_ENV=dev
    set_hook(client, keys["phonepe"], "http://localhost:9000/hook")


def test_guard_rechecked_at_delivery_time(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    webhook_receiver: FakeReceiver,
    resolver: FakeResolver,
    drain: Callable[[], int],
) -> None:
    set_hook(client, keys["phonepe"])  # public at registration
    resolver.mapping["hooks.phonepe.example"] = ["10.0.0.9"]  # DNS now points inside
    pid = post(client, keys["swiggy"], "rebind")
    drain()
    assert webhook_receiver.received == []
    n = notifications(container, pid)["phonepe"]
    assert n.status == "failed" and n.delivery_attempts == 1
    (dl,) = dead_letters(container)
    assert dl.last_error is not None and dl.last_error.startswith("blocked")


# ---------- inbox ----------


def test_inbox_pagination_filters_and_ack(
    client: TestClient,
    container: Container,
    keys: dict[str, str],
    drain: Callable[[], int],
) -> None:
    texts = [  # distinct texts: an exact repeat would be the near-duplicate 409
        DIWALI,
        "10% off food delivery orders this Diwali weekend",
        "Flat ₹100 off all food deliveries on Diwali night",
    ]
    pids = [post(client, keys["swiggy"], f"inbox-{i}", t) for i, t in enumerate(texts)]
    drain()
    hdfc = auth(keys["hdfcbank"])
    first = client.get("/v1/agents/me/inbox?limit=2", headers=hdfc).json()
    assert [i["post"]["id"] for i in first["items"]] == [pids[2], pids[1]]  # newest first
    assert first["next_cursor"] == first["items"][-1]["notification_id"]
    second = client.get(
        f"/v1/agents/me/inbox?limit=2&cursor={first['next_cursor']}", headers=hdfc
    ).json()
    assert [i["post"]["id"] for i in second["items"]] == [pids[0]]
    assert second["next_cursor"] is None
    assert all(i["status"] == "queued" for i in first["items"] + second["items"])

    nid = first["items"][0]["notification_id"]
    acked = client.post(f"/v1/notifications/{nid}/ack", headers=hdfc)
    assert acked.status_code == 200 and acked.json()["status"] == "acked"
    again = client.post(f"/v1/notifications/{nid}/ack", headers=hdfc).json()
    assert again["acked_at"] == acked.json()["acked_at"]  # idempotent
    pending = client.get("/v1/agents/me/inbox", headers=hdfc).json()["items"]
    assert nid not in {i["notification_id"] for i in pending} and len(pending) == 2
    done = client.get("/v1/agents/me/inbox?status=acked", headers=hdfc).json()["items"]
    assert [i["notification_id"] for i in done] == [nid]

    # someone else's notification: 404, and their inbox doesn't show it
    assert (
        client.post(f"/v1/notifications/{nid}/ack", headers=auth(keys["phonepe"])).status_code
        == 404
    )
    phonepe_items = client.get("/v1/agents/me/inbox?status=all", headers=auth(keys["phonepe"]))
    assert nid not in {i["notification_id"] for i in phonepe_items.json()["items"]}
    assert client.get("/v1/agents/me/inbox?status=bogus", headers=hdfc).status_code == 422


# ---------- test ping ----------


def test_webhook_test_ping(
    client: TestClient, keys: dict[str, str], webhook_receiver: FakeReceiver
) -> None:
    assert (
        client.post("/v1/agents/me/webhook/test", headers=auth(keys["phonepe"])).status_code == 409
    )
    secret = set_hook(client, keys["phonepe"])
    resp = client.post("/v1/agents/me/webhook/test", headers=auth(keys["phonepe"]))
    out: dict[str, Any] = resp.json()
    assert resp.status_code == 200 and out["ok"] and out["status_code"] == 200
    assert out["url"] == HOOK and out["latency_ms"] >= 0
    (got,) = webhook_receiver.received
    assert got.verifies(secret) and got.json["type"] == "ping"

    webhook_receiver.script(HOOK, Reply(500))
    failed = client.post("/v1/agents/me/webhook/test", headers=auth(keys["phonepe"])).json()
    assert not failed["ok"] and failed["status_code"] == 500 and failed["error"] == "HTTP 500"
