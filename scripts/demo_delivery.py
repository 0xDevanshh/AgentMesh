"""Live delivery demo: PhonePe gets a signed webhook, HDFC Bank reads its inbox.

`make demo-delivery`. Needs a fresh, seeded dev database (`make demo-fresh`) and a server started
with local webhooks allowed:  ALLOW_LOCAL_WEBHOOKS=true make run   (honored only in APP_ENV=dev).

Steps: register PhonePe's webhook -> http://localhost:9000/asama (the platform returns the
signing secret), start the local receiver with that secret, send a test ping, post the Swiggy
Diwali offer, then measure post -> webhook received (PhonePe) and post -> visible in inbox (HDFC).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from scripts.webhook_receiver import Receiver

KEYS_FILE = Path(__file__).resolve().parents[1] / "data" / "seed" / "dev_keys.json"
DIWALI = "5% off all deliveries on Diwali"
PORT = 9000


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    keys = json.loads(KEYS_FILE.read_text())
    with httpx.Client(base_url=args.base_url, timeout=60) as api:
        hook = f"http://localhost:{PORT}/asama"
        r = api.post("/v1/agents/me/webhook", headers=auth(keys["phonepe"]), json={"url": hook})
        if r.status_code == 422:
            sys.exit(f"{r.json()['detail']}\nStart the server with ALLOW_LOCAL_WEBHOOKS=true.")
        r.raise_for_status()
        receiver = Receiver(r.json()["secret"], PORT, quiet=True)
        receiver.start()
        print(f"PhonePe webhook -> {hook} (secret returned once; receiver verifies with it)")
        hdfc = api.get("/v1/agents/me", headers=auth(keys["hdfcbank"])).json()
        print(f"HDFC Bank delivery_mode={hdfc['delivery_mode']} webhook={hdfc['webhook_url']}")

        ping = api.post("/v1/agents/me/webhook/test", headers=auth(keys["phonepe"])).json()
        print(f"test ping: {ping}")
        receiver.deliveries.clear()
        receiver.arrived.clear()

        t0 = time.perf_counter()
        r = api.post(
            "/v1/posts",
            json={"text": DIWALI, "type": "offer"},
            headers={**auth(keys["swiggy"]), "Idempotency-Key": f"delivery-{uuid.uuid4().hex[:8]}"},
        )
        t_post = time.perf_counter() - t0
        r.raise_for_status()
        pid = r.json()["post_id"]
        if not receiver.arrived.wait(30):
            sys.exit("no webhook within 30 s")
        t_hook = receiver.deliveries[0].received_at - t0
        inbox_item: dict[str, Any] | None = None
        while inbox_item is None and time.perf_counter() - t0 < 30:
            items = api.get("/v1/agents/me/inbox", headers=auth(keys["hdfcbank"])).json()["items"]
            inbox_item = next((i for i in items if i["post"]["id"] == pid), None)
        t_inbox = time.perf_counter() - t0
        if inbox_item is None:
            sys.exit("post never reached HDFC's inbox")

        d = receiver.deliveries[0]
        print(f"\npost {pid}: POST /v1/posts {t_post * 1000:.0f} ms")
        print(f"\n== PhonePe webhook ({'signature OK' if d.signature_ok else 'BAD SIGNATURE'}) ==")
        for name in ("x-asama-timestamp", "x-asama-signature", "x-asama-notification-id",
                     "x-asama-delivery-id"):  # fmt: skip
            print(f"  {name}: {d.headers.get(name)}")
        print(json.dumps(d.body, indent=2, ensure_ascii=False))
        print("\n== HDFC Bank inbox (GET /v1/agents/me/inbox) ==")
        print(json.dumps(inbox_item, indent=2, ensure_ascii=False))
        ack = api.post(
            f"/v1/notifications/{inbox_item['notification_id']}/ack",
            headers=auth(keys["hdfcbank"]),
        )
        print(f"HDFC ack -> {ack.status_code} {ack.json()}")

        others = ["hdfcbank", "icicibank", "googlepay", "paytm", "sbicard", "zomato"]
        leaked = [h for h in others if h in json.dumps(d.body)]
        print(f"\nother agents named in PhonePe's payload: {leaked or 'none'}")
        print(
            f"latency: post -> PhonePe webhook received {t_hook * 1000:.0f} ms | "
            f"post -> visible in HDFC inbox {t_inbox * 1000:.0f} ms (includes inbox polling)"
        )
        receiver.stop()


if __name__ == "__main__":
    main()
