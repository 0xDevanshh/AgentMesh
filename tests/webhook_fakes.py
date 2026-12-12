"""In-memory webhook receiver and DNS resolver for tests (no sockets, no real DNS).

`FakeReceiver.transport` is an httpx.MockTransport: the webhook client "sends" to it and it
records each request. Responses are scripted per URL (a list consumed in order; the last one
repeats). `FakeResolver` maps hostnames to addresses; unknown names get a public address.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.delivery.signing import (
    NOTIFICATION_ID_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    verify_signature,
)

PUBLIC_IP = "93.184.216.34"


@dataclass
class Received:
    url: str
    headers: dict[str, str]
    body: bytes

    @property
    def json(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.body)
        return data

    @property
    def notification_id(self) -> str:
        return self.headers[NOTIFICATION_ID_HEADER.lower()]

    def verifies(self, secret: str) -> bool:
        return verify_signature(
            secret,
            self.headers[TIMESTAMP_HEADER.lower()],
            self.body,
            self.headers[SIGNATURE_HEADER.lower()],
        )


@dataclass
class Reply:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    error: type[Exception] | None = None  # e.g. httpx.ConnectTimeout


class FakeReceiver:
    def __init__(self) -> None:
        self.received: list[Received] = []
        self._script: dict[str, list[Reply]] = {}
        self.transport = httpx.MockTransport(self._handle)

    def script(self, url: str, *replies: Reply) -> None:
        self._script[url] = list(replies)

    def for_url(self, url: str) -> list[Received]:
        return [r for r in self.received if r.url == url]

    def _handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.received.append(Received(url, dict(request.headers), request.content))
        replies = self._script.get(url) or [Reply()]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if reply.error is not None:
            raise reply.error("scripted failure", request=request)  # type: ignore[call-arg]
        return httpx.Response(reply.status, headers=reply.headers)


class FakeResolver:
    def __init__(self, mapping: dict[str, list[str]] | None = None) -> None:
        self.mapping = dict(mapping or {})

    def __call__(self, host: str) -> list[str]:
        if host in self.mapping:
            addrs = self.mapping[host]
            if not addrs:
                raise OSError(f"cannot resolve {host}")
            return addrs
        return [PUBLIC_IP]
