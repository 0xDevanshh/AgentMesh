"""Webhook client over httpx.MockTransport: signing, status handling, guard, no redirects."""

from __future__ import annotations

import httpx

from app.delivery.webhook import Outgoing, WebhookClient
from tests.webhook_fakes import FakeReceiver, FakeResolver, Reply

URL = "https://hooks.phonepe.example/asama"


def client(receiver: FakeReceiver, resolver: FakeResolver | None = None) -> WebhookClient:
    return WebhookClient(
        timeout_seconds=1,
        concurrency=3,
        allow_local=False,
        resolver=resolver or FakeResolver(),
        transport=receiver.transport,
    )


def outgoing(url: str = URL, n: str = "n1") -> Outgoing:
    return Outgoing(url, "whsec_x", b'{"notification_id":"%s"}' % n.encode(), n, f"d-{n}")


def test_sends_signed_request_and_reports_success() -> None:
    rx = FakeReceiver()
    (res,) = client(rx).send_all([outgoing()])
    assert res.ok and res.status_code == 200 and res.error is None
    (got,) = rx.received
    assert got.verifies("whsec_x") and got.notification_id == "n1"
    assert got.headers["x-asama-delivery-id"] == "d-n1"


def test_failures_are_reported_per_item_not_raised() -> None:
    rx = FakeReceiver()
    rx.script(URL + "/503", Reply(503, {"Retry-After": "30"}))
    rx.script(URL + "/timeout", Reply(error=httpx.ConnectTimeout))
    rx.script(URL + "/refused", Reply(error=httpx.ConnectError))
    results = client(rx).send_all(
        [
            outgoing(URL + "/503", "a"),
            outgoing(URL + "/timeout", "b"),
            outgoing(URL + "/refused", "c"),
            outgoing(URL, "d"),
        ]
    )
    assert [r.ok for r in results] == [False, False, False, True]
    assert results[0].status_code == 503 and results[0].retry_after == "30"
    assert results[1].error == "timeout" and results[1].status_code is None
    assert results[2].error == "ConnectError"


def test_redirects_are_not_followed() -> None:
    rx = FakeReceiver()
    rx.script(URL, Reply(302, {"Location": "https://169.254.169.254/"}))
    (res,) = client(rx).send_all([outgoing()])
    assert not res.ok and res.status_code == 302
    assert len(rx.received) == 1  # the redirect target was never requested


def test_guard_blocks_at_send_time_without_sending() -> None:
    rx = FakeReceiver()
    resolver = FakeResolver({"hooks.phonepe.example": ["10.0.0.7"]})  # DNS changed
    (res,) = client(rx, resolver).send_all([outgoing()])
    assert res.blocked and not res.ok and "non-public" in (res.error or "")
    assert rx.received == []
