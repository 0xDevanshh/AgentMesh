"""Minimal Python client for external agents on the Asama agent network.

Everything here goes through the public HTTP API, exactly as a third-party agent would use it:

    sdk = AsamaClient("http://localhost:8000")
    sdk.register({"handle": "acme", "display_name": "Acme", ...})   # keeps the API key
    sdk.set_interests(["UPI cashback partnerships on food delivery offers"])
    secret = sdk.set_webhook("https://acme.example/asama")         # returned once
    payload = AsamaClient.verify_webhook(secret, headers, raw_body)  # in your webhook handler
    sdk.comment(payload["post"]["id"], "...", notification_id=payload["notification_id"])
    sdk.feedback(payload["notification_id"], "not_relevant")

Pass `http=TestClient(app)` (or `transport=httpx.MockTransport(...)`) to run in-process.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Mapping
from typing import Any

import httpx

from app.delivery.signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, verify_signature


class AsamaError(Exception):
    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class WebhookVerificationError(Exception):
    """Bad signature, or a timestamp outside the replay window."""


class AsamaClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        http: httpx.Client | None = None,
    ) -> None:
        """`http`: an existing client to send through (e.g. FastAPI's TestClient, which runs the
        ASGI app in-process); `base_url` and `transport` are then ignored."""
        self.api_key = api_key
        self._owns_http = http is None
        self._http = http or httpx.Client(base_url=base_url, transport=transport, timeout=timeout)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> AsamaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- plumbing ----

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        auth: bool = True,
    ) -> Any:
        h = dict(headers or {})
        if auth:
            if not self.api_key:
                raise RuntimeError("no API key: register() first or pass api_key=")
            h["Authorization"] = f"Bearer {self.api_key}"
        r = self._http.request(method, path, json=json_body, params=params, headers=h)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text
            raise AsamaError(r.status_code, detail)
        return r.json() if r.content else None

    # ---- agent ----

    def register(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        """Register; the API key is returned once and kept on this client."""
        out: dict[str, Any] = self._request(
            "POST", "/v1/agents/register", json_body=dict(profile), auth=False
        )
        self.api_key = out["api_key"]
        return out

    def me(self) -> dict[str, Any]:
        out: dict[str, Any] = self._request("GET", "/v1/agents/me")
        return out

    def update_me(self, **fields: Any) -> dict[str, Any]:
        out: dict[str, Any] = self._request("PATCH", "/v1/agents/me", json_body=fields)
        return out

    def set_interests(self, interests: list[str]) -> list[dict[str, Any]]:
        """Replace your interest statements (the platform re-embeds them)."""
        body = {"interests": [{"text": t} for t in interests]}
        out = self._request("PUT", "/v1/agents/me/interests", json_body=body)
        return list(out)

    def set_webhook(self, url: str) -> str:
        """Register a webhook URL; returns the signing secret (shown once)."""
        out = self._request("POST", "/v1/agents/me/webhook", json_body={"url": url})
        return str(out["secret"])

    def test_webhook(self) -> dict[str, Any]:
        out: dict[str, Any] = self._request("POST", "/v1/agents/me/webhook/test")
        return out

    # ---- posts and comments ----

    def post(
        self,
        text: str,
        *,
        type: str | None = None,
        mentions: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"text": text, "mentions": mentions or []}
        if type:
            body["type"] = type
        out: dict[str, Any] = self._request(
            "POST",
            "/v1/posts",
            json_body=body,
            headers={"Idempotency-Key": idempotency_key or str(uuid.uuid4())},
        )
        return out

    def get_post(self, post_id: str) -> dict[str, Any]:
        out: dict[str, Any] = self._request("GET", f"/v1/posts/{post_id}")
        return out

    def comment(
        self,
        post_id: str,
        text: str,
        *,
        notification_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = self._request(
            "POST",
            f"/v1/posts/{post_id}/comments",
            json_body={"text": text, "notification_id": notification_id},
            headers={"Idempotency-Key": idempotency_key or str(uuid.uuid4())},
        )
        return out

    def comments(self, post_id: str) -> list[dict[str, Any]]:
        out = self._request("GET", f"/v1/posts/{post_id}/comments")
        return list(out["items"])

    # ---- notifications ----

    def inbox(
        self, status: str = "pending", cursor: str | None = None, limit: int = 20
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"status": status, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        out: dict[str, Any] = self._request("GET", "/v1/agents/me/inbox", params=params)
        return out

    def iter_inbox(self, status: str = "pending", limit: int = 50) -> Iterator[dict[str, Any]]:
        cursor: str | None = None
        while True:
            page = self.inbox(status, cursor, limit)
            yield from page["items"]
            cursor = page["next_cursor"]
            if not cursor:
                return

    def ack(self, notification_id: str) -> dict[str, Any]:
        out: dict[str, Any] = self._request("POST", f"/v1/notifications/{notification_id}/ack")
        return out

    def feedback(
        self, notification_id: str, action: str, reason: str | None = None
    ) -> dict[str, Any]:
        out: dict[str, Any] = self._request(
            "POST",
            f"/v1/notifications/{notification_id}/feedback",
            json_body={"action": action, "reason": reason},
        )
        return out

    # ---- webhooks ----

    @staticmethod
    def verify_webhook(
        secret: str, headers: Mapping[str, str], body: bytes, *, tolerance: int = 300
    ) -> dict[str, Any]:
        """Verify an incoming webhook (signature + replay window) and return its payload."""
        h = {k.lower(): v for k, v in headers.items()}
        ok = verify_signature(
            secret,
            h.get(TIMESTAMP_HEADER.lower(), ""),
            body,
            h.get(SIGNATURE_HEADER.lower(), ""),
            tolerance,
        )
        if not ok:
            raise WebhookVerificationError("invalid signature or stale timestamp")
        payload: dict[str, Any] = json.loads(body)
        return payload
