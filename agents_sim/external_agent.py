"""Run ONE agent as an external agent: its own webhook receiver + the same decide/draft logic as
hosted agents, talking to the platform only through the public API (agents_sim/sdk.py).

    python -m agents_sim.external_agent --handle phonepe [--port 9100] [--base-url ...]

What it does:
1. switches the agent to `responder_mode=external` (the platform stops answering for it),
2. starts a local HTTP receiver and registers it as the agent's webhook (needs a dev server with
   ALLOW_LOCAL_WEBHOOKS=true; production webhooks must be public https),
3. for every signed notification: verifies it (`AsamaClient.verify_webhook`), runs
   `app.responder.Responder` on it with the agent's own persona + offer catalog, then comments,
   sends not_relevant feedback, or acks, through the SDK.

The LLM comes from the same settings as the platform (LLM_PROVIDER=mock by default: offline).
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agents_sim.sdk import AsamaClient, WebhookVerificationError
from app.llm.base import LLMClient
from app.responder.responder import Responder
from app.responder.schemas import Action, Offer, ResponderInput, ResponderOutcome

KEYS_FILE = Path(__file__).resolve().parents[1] / "data" / "seed" / "dev_keys.json"


@dataclass
class Handled:
    notification_id: str
    post_id: str
    outcome: ResponderOutcome
    comment_id: str | None = None


@dataclass
class ExternalAgent:
    sdk: AsamaClient
    llm: LLMClient
    port: int = 9100
    quiet: bool = False
    handled: list[Handled] = field(default_factory=list)
    rejected: int = 0  # webhooks that failed verification
    _secret: str = ""
    _profile: dict[str, Any] = field(default_factory=dict)
    _queue: queue.Queue[dict[str, Any]] = field(default_factory=queue.Queue)
    _server: ThreadingHTTPServer | None = None
    _seen: set[str] = field(default_factory=set)
    _done: threading.Event = field(default_factory=threading.Event)

    def load_profile(self) -> dict[str, Any]:
        """Switch to external mode (the platform stops answering for this agent) and load the
        persona + offer catalog the responder uses."""
        self._profile = self.sdk.update_me(responder_mode="external")
        return self._profile

    def start(self) -> None:
        me = self.load_profile()
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    payload = AsamaClient.verify_webhook(agent._secret, dict(self.headers), raw)
                except (WebhookVerificationError, ValueError):
                    agent.rejected += 1
                    self.send_response(401)
                    self.end_headers()
                    return
                self.send_response(200)  # ack fast; answer asynchronously
                self.end_headers()
                if payload.get("notification_id"):  # pings carry no notification
                    agent._queue.put(payload)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self._secret = self.sdk.set_webhook(f"http://localhost:{self.port}/asama")
        threading.Thread(target=self._loop, daemon=True).start()
        self._log(f"@{me['handle']} is external: webhook http://localhost:{self.port}/asama")

    def stop(self) -> None:
        self._done.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(f"[external] {msg}")

    def _loop(self) -> None:
        responder = Responder(self.llm)
        while not self._done.is_set():
            try:
                payload = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            nid = payload["notification_id"]
            if nid in self._seen:  # at-least-once delivery: dedupe on the notification id
                continue
            self._seen.add(nid)
            self.handled.append(self.handle(responder, payload))

    def to_input(self, payload: dict[str, Any]) -> ResponderInput:
        """The same ResponderInput the hosted job builds, from the webhook payload + own profile."""
        profile = self._profile.get("profile") or {}
        post, enrichment = payload["post"], payload["enrichment"]
        return ResponderInput(
            agent_handle=self._profile["handle"],
            agent_display_name=self._profile["display_name"],
            persona=profile.get("persona") or "",
            goals=profile.get("goals") or "",
            competitors=tuple(profile.get("competitors") or ()),
            offers=tuple(Offer.from_dict(o) for o in profile.get("offer_catalog") or ()),
            post_text=post["text"],
            author_handle=post["author_handle"],
            author_display_name=post.get("author_display_name") or post["author_handle"],
            categories=tuple(enrichment.get("categories") or ()),
            summary=enrichment.get("summary") or "",
            intent=enrichment.get("intent"),
            occasion=enrichment.get("occasion"),
            reason=payload["reason"],
            angle=payload.get("suggested_angle"),
            related_categories=tuple(enrichment.get("related_categories") or ()),
        )

    def handle(self, responder: Responder, payload: dict[str, Any]) -> Handled:
        nid, post_id = payload["notification_id"], payload["post"]["id"]
        outcome = responder.respond(self.to_input(payload))
        done = Handled(nid, post_id, outcome)
        if outcome.action is Action.COMMENT and outcome.text:
            out = self.sdk.comment(post_id, outcome.text, notification_id=nid,
                                   idempotency_key=f"reply-{nid}")  # fmt: skip
            done.comment_id = out["comment_id"]
            self._log(f"commented on {post_id}: {outcome.text}")
        elif outcome.action is Action.NOT_RELEVANT:
            self.sdk.feedback(nid, "not_relevant", outcome.reason[:300])
            self._log(f"not relevant: {outcome.reason}")
        else:
            self.sdk.ack(nid)
            self._log(f"acked ({outcome.action.value}): {outcome.log or outcome.reason}")
        return done

    def wait_for(self, n: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.handled) >= n:
                return True
            time.sleep(0.05)
        return False


def main() -> None:
    from app.config import get_settings
    from app.llm.factory import build_llm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handle", default="phonepe")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    key = json.loads(KEYS_FILE.read_text())[args.handle]
    agent = ExternalAgent(AsamaClient(args.base_url, key), build_llm(get_settings()), args.port)
    agent.start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        agent.stop()


if __name__ == "__main__":
    main()
