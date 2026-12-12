"""Webhook HTTP client: signed POSTs, sent concurrently with bounded parallelism.

No database access here: the delivery job (app/delivery/dispatcher.py) reads what to send,
commits nothing while this runs, then writes every result in one statement. Each send re-checks
the SSRF guard first (DNS may have changed since the webhook was registered), never follows
redirects, and doesn't read the response body (a receiver can't make us download anything).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from app.delivery.signing import signed_headers
from app.delivery.url_guard import Resolver, UnsafeWebhookURL, check_webhook_url


@dataclass(frozen=True)
class Outgoing:
    url: str
    secret: str
    body: bytes
    notification_id: str
    delivery_id: str


@dataclass(frozen=True)
class SendResult:
    ok: bool
    status_code: int | None = None
    latency_ms: float = 0.0
    error: str | None = None
    retry_after: str | None = None  # raw header value
    blocked: bool = False  # refused by the SSRF guard: never sent


class WebhookClient:
    def __init__(
        self,
        *,
        timeout_seconds: float,
        concurrency: int,
        allow_local: bool,
        resolver: Resolver,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        self._concurrency = concurrency
        self.allow_local = allow_local
        self.resolver = resolver
        # Tests swap in httpx.MockTransport / an ASGI transport; None = real network.
        self.transport = transport

    def check_url(self, url: str) -> None:
        """Raise UnsafeWebhookURL if `url` isn't an allowed target (blocking DNS lookup)."""
        check_webhook_url(url, allow_local=self.allow_local, resolver=self.resolver)

    def send_all(self, items: Sequence[Outgoing]) -> list[SendResult]:
        """Send every item (concurrently) and return results in the same order.

        Synchronous entry point for job handlers and sync routes, which run in worker threads
        without an event loop of their own.
        """
        if not items:
            return []
        return asyncio.run(self._send_all(items))

    async def _send_all(self, items: Sequence[Outgoing]) -> list[SendResult]:
        sem = asyncio.Semaphore(self._concurrency)
        async with httpx.AsyncClient(
            timeout=self._timeout, follow_redirects=False, transport=self.transport
        ) as client:
            return list(await asyncio.gather(*(self._send(client, sem, it) for it in items)))

    async def _send(
        self, client: httpx.AsyncClient, sem: asyncio.Semaphore, item: Outgoing
    ) -> SendResult:
        async with sem:
            try:
                await asyncio.to_thread(self.check_url, item.url)
            except UnsafeWebhookURL as exc:
                return SendResult(ok=False, error=f"blocked: {exc}", blocked=True)
            headers = signed_headers(
                item.secret,
                item.body,
                notification_id=item.notification_id,
                delivery_id=item.delivery_id,
            )
            t0 = time.perf_counter()
            try:
                request = client.build_request("POST", item.url, content=item.body, headers=headers)
                response = await client.send(request, stream=True)
                await response.aclose()  # status + headers only; the body is never read
            except httpx.TimeoutException:
                return SendResult(ok=False, latency_ms=_ms(t0), error="timeout")
            except Exception as exc:  # connect errors, TLS, bad URL: one failure, not the batch
                return SendResult(ok=False, latency_ms=_ms(t0), error=f"{type(exc).__name__}")
            code = response.status_code
            return SendResult(
                ok=200 <= code < 300,
                status_code=code,
                latency_ms=_ms(t0),
                error=None if 200 <= code < 300 else f"HTTP {code}",
                retry_after=response.headers.get("retry-after"),
            )


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
