"""Webhook circuit breaker end to end: opens after 5 consecutive failures, defers (no attempt
used, inbox still shows the notification), half-opens after 60 s with one trial request."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import Settings
from app.container import Container
from app.db.base import utcnow
from app.db.models import Job, WebhookCircuit
from app.delivery.dispatcher import DELIVER_NOTIFICATIONS
from tests.helpers import auth, make_settings
from tests.integration.test_delivery import HOOK, notifications, post, set_hook
from tests.webhook_fakes import FakeReceiver, Reply

pytestmark = pytest.mark.integration

PAYMENT_APPS = ("phonepe", "paytm", "googlepay")
ALL_PARTNERS = (*PAYMENT_APPS, "hdfcbank", "icicibank", "sbicard")
SECOND_OFFER = "Weekend biryani fest: 30% off biryani orders, extra ₹50 off when you pay online"


@pytest.fixture
def settings() -> Settings:
    return make_settings(webhook_circuit_failures=5, webhook_circuit_open_seconds=60)


@pytest.fixture
def keys(seeded_external: dict[str, str]) -> dict[str, str]:
    return seeded_external


def circuit(container: Container) -> WebhookCircuit | None:
    with container.session_factory() as s:
        return s.get(WebhookCircuit, HOOK)


def run_due(container: Container) -> int:
    return container.jobs.run_until_idle(include_delayed=False)


def shift_clock(container: Container, seconds: float) -> datetime:
    later = utcnow() + timedelta(seconds=seconds)
    container.dispatcher.clock = lambda: later
    return later


def test_opens_after_five_failures_defers_without_using_attempts_then_recovers(
    client: TestClient, container: Container, keys: dict[str, str], webhook_receiver: FakeReceiver
) -> None:
    for h in ALL_PARTNERS:  # one shared endpoint, so one post fails it 6 times in a row
        set_hook(client, keys[h])
    webhook_receiver.script(HOOK, Reply(500))
    first = post(client, keys["swiggy"], "cb-1")
    run_due(container)
    failed = notifications(container, first)
    assert {h for h in ALL_PARTNERS if h in failed} == set(ALL_PARTNERS)
    assert len(webhook_receiver.for_url(HOOK)) == 6
    c = circuit(container)
    assert c is not None and c.state == "open" and c.consecutive_failures >= 5

    second = post(client, keys["swiggy"], "cb-2", SECOND_OFFER)
    run_due(container)
    assert len(webhook_receiver.for_url(HOOK)) == 6  # nothing sent while open
    deferred = {h: n for h, n in notifications(container, second).items() if h in PAYMENT_APPS}
    assert deferred
    for n in deferred.values():
        assert n.status == "queued" and n.delivery_attempts == 0  # no attempt used up
        assert n.last_delivery_error and n.last_delivery_error.startswith("circuit open")
    inbox = client.get(
        "/v1/agents/me/inbox", params={"status": "pending"}, headers=auth(keys["phonepe"])
    ).json()["items"]
    assert second in {i["post"]["id"] for i in inbox}  # the inbox still has it
    with container.session_factory() as s:
        retry = s.scalars(
            select(Job).where(
                Job.type == DELIVER_NOTIFICATIONS,
                Job.status == "queued",
                Job.payload["post_id"].astext == second,
            )
        ).one()
    assert retry.run_after >= c.opened_at + timedelta(seconds=55)

    shift_clock(container, 61)  # half-open: one trial, it succeeds, the rest follow
    webhook_receiver.script(HOOK, Reply(200))
    container.jobs.run_until_idle(include_delayed=True)
    c = circuit(container)
    assert c is not None and c.state == "closed" and c.consecutive_failures == 0
    for h, n in notifications(container, second).items():
        if h in PAYMENT_APPS:
            assert n.status == "delivered" and n.delivery_attempts == 1
    for h in ALL_PARTNERS:
        n = notifications(container, first)[h]
        assert n.status == "delivered" and n.delivery_attempts == 2


def test_half_open_sends_one_trial_and_a_failed_trial_reopens(
    client: TestClient, container: Container, keys: dict[str, str], webhook_receiver: FakeReceiver
) -> None:
    for h in PAYMENT_APPS:
        set_hook(client, keys[h])
    with container.session_factory() as s:
        opened = utcnow() - timedelta(seconds=61)
        s.add(WebhookCircuit(endpoint=HOOK, state="open", consecutive_failures=5,
                             opened_at=opened, updated_at=opened))  # fmt: skip
        s.commit()
    webhook_receiver.script(HOOK, Reply(500))
    pid = post(client, keys["swiggy"], "cb-trial")
    run_due(container)
    assert len(webhook_receiver.for_url(HOOK)) == 1  # one trial request, not three
    c = circuit(container)
    assert c is not None and c.state == "open" and c.opened_at > opened  # timer restarted
    notes = {h: n for h, n in notifications(container, pid).items() if h in PAYMENT_APPS}
    assert sorted(n.delivery_attempts for n in notes.values()) == [0, 0, 1]
    assert all(n.status == "queued" for n in notes.values())

    shift_clock(container, 61)
    webhook_receiver.script(HOOK, Reply(200))
    container.jobs.run_until_idle(include_delayed=True)
    assert len(webhook_receiver.for_url(HOOK)) == 4  # failed trial + new trial + the other two
    assert all(
        n.status == "delivered"
        for h, n in notifications(container, pid).items()
        if h in PAYMENT_APPS
    )
    c = circuit(container)
    assert c is not None and c.state == "closed"
