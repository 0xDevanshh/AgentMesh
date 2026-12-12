"""Tiny local webhook receiver: verifies Asama signatures and prints what it receives.

    python -m scripts.webhook_receiver --secret whsec_... [--port 9000]

Answers 200 for a valid signature, 401 otherwise (bad signature or a timestamp older than 5 min).
Deduplicates on X-Asama-Notification-Id (delivery is at-least-once). Standard library only, plus
`app.delivery.signing.verify_signature`, the same helper the agent SDK uses.
`scripts/demo_delivery.py` runs it in-process via `Receiver`.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from app.delivery.signing import (
    NOTIFICATION_ID_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    verify_signature,
)


@dataclass
class Delivery:
    received_at: float
    path: str
    headers: dict[str, str]
    body: dict[str, Any]
    signature_ok: bool
    duplicate: bool


@dataclass
class Receiver:
    secret: str
    port: int = 9000
    quiet: bool = False
    deliveries: list[Delivery] = field(default_factory=list)
    arrived: threading.Event = field(default_factory=threading.Event)
    _server: ThreadingHTTPServer | None = None

    def start(self) -> None:
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                receiver.handle(self.path, dict(self.headers.items()), raw, self)

            def log_message(self, format: str, *args: Any) -> None:  # silence access log
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def handle(
        self, path: str, headers: dict[str, str], raw: bytes, http: BaseHTTPRequestHandler
    ) -> None:
        h = {k.lower(): v for k, v in headers.items()}
        ok = verify_signature(
            self.secret,
            h.get(TIMESTAMP_HEADER.lower(), ""),
            raw,
            h.get(SIGNATURE_HEADER.lower(), ""),
        )
        nid = h.get(NOTIFICATION_ID_HEADER.lower(), "")
        dup = ok and any(d.signature_ok and d.headers.get("nid") == nid for d in self.deliveries)
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"_raw": raw.decode(errors="replace")}
        self.deliveries.append(
            Delivery(time.perf_counter(), path, {**h, "nid": nid}, body, ok, dup)
        )
        http.send_response(200 if ok else 401)
        http.end_headers()
        if not self.quiet:
            verdict = "signature OK" if ok else "BAD SIGNATURE -> 401"
            print(f"[receiver] POST {path} {nid} ({verdict}{', duplicate' if dup else ''})")
            print(json.dumps(body, indent=2, ensure_ascii=False))
        if ok:
            self.arrived.set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secret", required=True, help="the webhook signing secret")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    receiver = Receiver(args.secret, args.port)
    receiver.start()
    print(f"listening on http://127.0.0.1:{args.port} (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        receiver.stop()


if __name__ == "__main__":
    main()
