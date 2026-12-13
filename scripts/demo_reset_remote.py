"""Reset a deployed demo: clear posts and notifications and re-seed the demo agents.

Usage: DEMO_API_URL=https://<service>.onrender.com DEMO_ADMIN_KEY=<key> make demo-reset-remote

Both values come from the environment so the admin key never appears in the command line,
shell history of the Makefile or this script's output.
"""

from __future__ import annotations

import os
import sys

import httpx


def main() -> int:
    """POST /v1/admin/demo/reset on the deployed backend and print the result."""
    base = os.environ.get("DEMO_API_URL", "").rstrip("/")
    key = os.environ.get("DEMO_ADMIN_KEY", "")
    if not base.startswith("https://") and not base.startswith("http://localhost"):
        print("Set DEMO_API_URL to the backend URL, e.g. https://<service>.onrender.com")
        return 2
    if not key:
        print("Set DEMO_ADMIN_KEY to the ADMIN_API_KEY configured on the server.")
        return 2
    print(f"Resetting the demo at {base} (a sleeping free-tier server can take ~1 min)...")
    try:
        r = httpx.post(f"{base}/v1/admin/demo/reset", headers={"X-Admin-Key": key}, timeout=120)
    except httpx.HTTPError as exc:
        print(f"Request failed: {type(exc).__name__}")
        return 1
    if r.status_code != 200:
        detail = (
            r.json().get("detail", r.text[:200])
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text[:200]
        )
        print(f"Reset failed: HTTP {r.status_code}: {detail}")
        return 1
    body = r.json()
    tables = len(body["cleared_tables"])
    print(f"Done: {body['seeded']} demo agents re-seeded; cleared {tables} tables.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
