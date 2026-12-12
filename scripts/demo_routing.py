"""Live routing demo: Swiggy posts the Diwali offer; print the routing trace as a table.

`make demo-routing` (needs `make migrate`, `make seed` and a running `make run`). Keys come from
data/seed/dev_keys.json (written by `make seed`, git-ignored).

Timing: the FIRST post after a server start is the cold path (agent catalog cache built,
pool connections opened). A second identical post with a new Idempotency-Key is routed warm.
Both are reported from the server's own routing metrics plus client-side request latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

KEYS_FILE = Path(__file__).resolve().parents[1] / "data" / "seed" / "dev_keys.json"
DIWALI = "5% off all deliveries on Diwali"


def wait_for_server(client: httpx.Client) -> None:
    for _ in range(120):
        try:
            if client.get("/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    sys.exit("server did not come up: run `make run` first")


def post_and_route(client: httpx.Client, key: str, idem: str) -> tuple[str, dict[str, float]]:
    h = {"Authorization": f"Bearer {key}", "Idempotency-Key": idem}
    t0 = time.perf_counter()
    r = client.post("/v1/posts", headers=h, json={"text": DIWALI, "type": "offer"})
    t_post = time.perf_counter() - t0
    r.raise_for_status()
    pid = r.json()["post_id"]
    status = "processing"
    while status not in ("routed", "failed") and time.perf_counter() - t0 < 60:
        time.sleep(0.1)
        status = client.get(f"/v1/posts/{pid}", headers=h).json()["routing_status"]
    if status != "routed":
        sys.exit(f"post {pid} ended in status {status!r}")
    return pid, {
        "post_request_ms": t_post * 1000,
        "post_to_routed_ms": (time.perf_counter() - t0) * 1000,
    }


def print_table(trace: dict[str, Any]) -> None:
    print("\nExpanded categories:")
    for c in trace["categories"]:
        how = (
            f"derived via {c['via']} ({c['relation']}, edge {c['edge_weight']})"
            if c["derived"]
            else "direct"
        )
        print(f"  {c['name']:<15} conf {c['confidence']:.2f}  {how}")
    hdr = (
        f"{'agent':<13}{'sources':<11}{'sem':>5}{'tags':>6}  {'matched relation':<40}"
        f"{'score':>6}  {'decision':<9}{'stage':<7}"
    )
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for c in trace["candidates"]:
        f = (c["features"] or {}).get("features") or {}
        tm = f.get("tag_match") or {}
        if tm.get("derived"):
            rel = f"{tm['via']}->{tm['value']} {tm['relation']}"
        elif tm:
            rel = f"{tm['value']} (direct {tm['kind']})"
        else:
            rel = "-"
        sem, tags, score = f.get("semantic"), f.get("tags"), c["score"]
        print(
            f"{c['handle']:<13}{','.join(c['sources']):<11}"
            f"{'-' if sem is None else f'{sem:.2f}':>5}{'-' if tags is None else f'{tags:.2f}':>6}"
            f"  {rel:<40}{'-' if score is None else f'{score:.3f}':>6}  "
            f"{c['decision']:<9}{c['stage']:<7}"
        )
        for line in textwrap.wrap(c["reason"], 100):
            print("      " + line)


def print_latency(label: str, client_ms: dict[str, float], metrics: dict[str, Any]) -> None:
    lat = metrics["latency_ms"]
    print(
        f"{label}: POST {client_ms['post_request_ms']:.0f} ms, post->routed "
        f"{client_ms['post_to_routed_ms']:.0f} ms | server routing total {lat['total']:.0f} ms = "
        f"catalog {lat.get('catalog', 0):.0f} ms (rebuilt: {lat.get('catalog_rebuilt')}) + "
        f"DB {lat.get('db', 0):.0f} ms ({lat.get('queries', '?')} SQL statements) + "
        f"in-process {lat.get('in_process', 0):.1f} ms + judge LLM {lat['judge_llm']:.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if not KEYS_FILE.exists():
        sys.exit(f"{KEYS_FILE} not found: run `make seed` first")
    keys = json.loads(KEYS_FILE.read_text())
    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        wait_for_server(client)
        auth = {"Authorization": f"Bearer {keys['swiggy']}"}
        run = uuid.uuid4().hex[:8]
        pid, cold = post_and_route(client, keys["swiggy"], f"demo-diwali-{run}-cold")
        trace = client.get(f"/v1/posts/{pid}/routing", headers=auth).json()
        other = client.get(
            f"/v1/posts/{pid}/routing", headers={"Authorization": f"Bearer {keys['phonepe']}"}
        )
        print(f"post {pid}: routed; GET /routing as @phonepe -> {other.status_code} (author only)")
        m = trace["metrics"]
        print("funnel:", json.dumps({k: m[k] for k in m if k not in ("latency_ms", "post_id")}))
        print_table(trace)
        print()
        print_latency("cold (first post)", cold, m)
        for i in range(3):
            pid2, warm = post_and_route(client, keys["swiggy"], f"demo-diwali-{run}-warm{i}")
            m2 = client.get(f"/v1/posts/{pid2}/routing", headers=auth).json()["metrics"]
            print_latency(f"warm #{i + 1}", warm, m2)
        t = []
        for _i in range(5):
            t0 = time.perf_counter()
            client.get(f"/v1/posts/{pid}/routing", headers=auth).raise_for_status()
            t.append((time.perf_counter() - t0) * 1000)
        print(f"warm GET /routing x5: avg {sum(t) / len(t):.0f} ms, min {min(t):.0f} ms")


if __name__ == "__main__":
    main()
