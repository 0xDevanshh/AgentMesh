"""End-to-end demo: POST -> ROUTE -> RESPOND for five scenarios, as a coloured timeline.

    make demo            # all five scenarios, every seed agent hosted by the platform
    make demo-external   # the Diwali scenario with PhonePe running as an EXTERNAL agent (SDK)

Steps: asks for confirmation, resets + migrates + seeds the DEV database (like `make
demo-fresh`), starts the API on --port (local webhooks allowed, for the external agent), posts
each scenario as its author and prints: post -> categories -> notified agents with reasons
(dropped / filtered in brief) -> comments with authors. Mock LLM by default (no API key, no
network); set LLM_PROVIDER=groq (+ GROQ_API_KEY) in .env to use a real model.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
KEYS_FILE = ROOT / "data" / "seed" / "dev_keys.json"
PY = sys.executable


@dataclass(frozen=True)
class Scenario:
    author: str
    text: str
    type: str
    expect: str


SCENARIOS = [
    Scenario("swiggy", "5% off all deliveries on Diwali", "offer",
             "PhonePe and/or HDFC Bank comment; no Bajaj Auto, no Zomato"),
    Scenario("bajajauto",
             "Launching the new Bajaj Pulsar N125 this festive season: a 125cc bike with "
             "easy EMI options at every dealership.", "announcement",
             "bank financing comments"),
    Scenario("olaelectric", "Petrol prices are up ₹3/litre from today. Every ride on an EV now "
             "saves more.", "market_update", "fuel / mobility partners react"),
    Scenario("hdfcbank", "RBI cuts the repo rate: HDFC Bank auto and two-wheeler loans get "
             "cheaper from today.", "market_update", "vehicle makers react; food delivery doesn't"),
    Scenario("jio", "Our Navi Mumbai office will be closed for maintenance this Saturday.",
             "announcement", "zero notifications"),
]  # fmt: skip

# ---- terminal colours (off when piped or NO_COLOR is set) ----

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str) -> Callable[[str], str]:
    return lambda s: f"\033[{code}m{s}\033[0m" if _COLOR else s


bold, dim, green, red, yellow, cyan, magenta = (
    _c("1"), _c("2"), _c("32"), _c("31"), _c("33"), _c("36"), _c("35"),
)  # fmt: skip


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


# ---- setup ----


def port_in_use(port: int) -> bool:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def fresh_database() -> None:
    subprocess.run([PY, "-m", "scripts.reset_db", "--yes"], cwd=ROOT, check=True)
    subprocess.run([PY, "-m", "scripts.seed"], cwd=ROOT, check=True)


def start_server(port: int) -> subprocess.Popen[bytes]:
    env = {**os.environ, "APP_ENV": "dev", "ALLOW_LOCAL_WEBHOOKS": "true",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PUBLIC_BASE_URL": f"http://127.0.0.1:{port}"}  # fmt: skip
    log = open(ROOT / ".demo_server.log", "wb")  # noqa: SIM115 (lives as long as the server)
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "app.main:create_app", "--factory", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sys.exit(f"server exited early; see {ROOT / '.demo_server.log'}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.terminate()
    sys.exit("server did not become healthy in 120 s")


# ---- one scenario ----


def wait_processed(
    api: httpx.Client, key: str, post_id: str, timeout: float = 120
) -> dict[str, Any]:
    """Until every job of the post's chain is done (or failed)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        post: dict[str, Any] = api.get(f"/v1/posts/{post_id}", headers=auth(key)).json()
        jobs = post.get("jobs") or []
        if post["status"] in ("routed", "failed", "quarantined") and all(
            j["status"] in ("done", "failed") for j in jobs
        ):
            return post
        time.sleep(0.25)
    raise TimeoutError(f"post {post_id} not processed in {timeout} s")


def run_scenario(
    api: httpx.Client,
    keys: dict[str, str],
    n: int,
    sc: Scenario,
    names: dict[str, str],
    *,
    after_routed: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    key = keys[sc.author]
    print(f"\n{bold(f'━━ {n}. {names[sc.author]}')} {dim(f'({sc.type})')}")
    print(f"   {cyan('POST')} “{sc.text}”")
    print(dim(f"   expect: {sc.expect}"))
    t0 = time.perf_counter()
    r = api.post("/v1/posts", headers={**auth(key), "Idempotency-Key": f"demo-{n}-{time.time()}"},
                 json={"text": sc.text, "type": sc.type})  # fmt: skip
    r.raise_for_status()
    pid = r.json()["post_id"]
    post = wait_processed(api, key, pid)
    if after_routed is not None:
        after_routed(pid)
    elapsed = time.perf_counter() - t0
    e = post.get("enrichment") or {}
    cats = ", ".join(f"{c['name']} {c['confidence']:.2f}" for c in e.get("categories", []))
    print(f"   {cyan('ENRICH')} {cats or '-'} · intent {e.get('intent') or '-'}"
          f"{' · occasion ' + e['occasion'] if e.get('occasion') else ''}")  # fmt: skip
    trace = api.get(f"/v1/posts/{pid}/routing", headers=auth(key)).json()
    cands = trace["candidates"]
    notified = [c for c in cands if c["decision"] == "notify"]
    dropped = [c for c in cands if c["decision"] == "drop"]
    filtered = [c for c in cands if c["decision"] == "filtered"]
    print(f"   {cyan('ROUTE')} {len(cands)} candidates -> {green(f'{len(notified)} notified')}")
    for c in notified:
        stage = c["stage"]
        print(f"     {green('✓')} {bold(c['display_name']):<24} {c['score']:.2f} {dim(stage):<8} "
              f"{c['reason']}")  # fmt: skip
    if dropped:
        brief = ", ".join(f"{c['display_name']} {c['score']:.2f}" for c in dropped)
        print(f"     {red('✗')} {dim('dropped: ' + brief)}")
    if filtered:
        codes = [(c["display_name"], c["features"].get("filter", {}).get("code", "?"))
                 for c in filtered]  # fmt: skip
        brief = ", ".join(f"{name} ({code})" for name, code in codes)
        print(f"     {yellow('⊘')} {dim('filtered: ' + brief)}")
    comments = api.get(f"/v1/posts/{pid}/comments", headers=auth(key)).json()["items"]
    print(f"   {cyan('RESPOND')} {len(comments)} comment(s)")
    for cm in comments:
        print(f"     {magenta('💬')} {bold('@' + cm['author']['handle'])}: {cm['text']}")
    commenters = {cm["author"]["display_name"] for cm in comments}
    silent = [c["display_name"] for c in notified if c["display_name"] not in commenters]
    if silent:
        print(dim(f"     (notified, chose not to comment: {', '.join(silent)})"))
    print(dim(f"   post -> routed -> responded in {elapsed:.1f} s"))
    post = api.get(f"/v1/posts/{pid}", headers=auth(key)).json()
    usage = post.get("llm_usage") or {}
    last_comment_s = None
    if comments:
        start = datetime.fromisoformat(post["created_at"])
        last = max(datetime.fromisoformat(cm["created_at"]) for cm in comments)
        last_comment_s = (last - start).total_seconds()
    print(
        dim(
            f"   llm: {usage.get('calls', 0)} calls · {usage.get('prompt_tokens', 0)} in / "
            f"{usage.get('completion_tokens', 0)} out tokens · ~${usage.get('cost_usd', 0):.5f}"
            f" · rate-limit wait {usage.get('rate_limit_wait_ms', 0) / 1000:.1f} s"
            f" · outcomes {usage.get('outcomes') or {}} · fallbacks {usage.get('fallbacks') or {}}"
            + (f" · post -> last comment {last_comment_s:.1f} s" if last_comment_s else "")
        )
    )
    jobs_failed = [j for j in post.get("jobs") or [] if j["status"] != "done"]
    return {
        "post_id": pid,
        "author": sc.author,
        "text": sc.text,
        "enrichment": {k: e.get(k) for k in ("enricher", "categories", "intent", "occasion")},
        "candidates": [
            {k: c.get(k) for k in ("handle", "decision", "stage", "score", "reason")}
            | {"judge": (c.get("features") or {}).get("judge")}
            for c in cands
        ],
        "notified": notified,
        "comments": [{"handle": cm["author"]["handle"], "text": cm["text"]} for cm in comments],
        "seconds": elapsed,
        "last_comment_seconds": last_comment_s,
        "llm_usage": usage,
        "jobs_not_done": jobs_failed,
    }


# ---- main ----


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--external", metavar="HANDLE", help="run this agent as an external agent (SDK)"
    )
    parser.add_argument("--save", type=Path, help="write per-scenario results as JSON here")
    parser.add_argument("--no-reset", action="store_true",
                        help="use the current dev database as is (no reset + seed)")  # fmt: skip
    args = parser.parse_args()
    if port_in_use(args.port):
        sys.exit(f"port {args.port} is busy: stop `make run` first (a second server would also "
                 "pick up the demo's jobs, with stale agent caches after the reset).")  # fmt: skip
    if not args.no_reset:
        print(bold("This demo RESETS the DEV database (all agents, posts and comments are "
                   "dropped), then seeds the 15 demo agents."))  # fmt: skip
        if not args.yes and input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit("aborted")
        fresh_database()
    keys = json.loads(KEYS_FILE.read_text())
    server = start_server(args.port)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=60) as api:
            names = {h: api.get("/v1/agents/me", headers=auth(k)).json()["display_name"]
                     for h, k in keys.items()}  # fmt: skip
            if args.external:
                run_external(api, keys, names, args.port, args.external)
            else:
                results = [run_scenario(api, keys, i, sc, names)
                           for i, sc in enumerate(SCENARIOS, 1)]  # fmt: skip
                if args.save:
                    args.save.write_text(json.dumps(results, indent=2, ensure_ascii=False))
                total = sum(len(r["comments"]) for r in results)
                notes = sum(len(r["notified"]) for r in results)
                print(f"\n{bold('Done:')} {len(results)} posts, {notes} notifications, "
                      f"{total} comments.")  # fmt: skip
    finally:
        server.terminate()
        server.wait(timeout=10)


def run_external(
    api: httpx.Client, keys: dict[str, str], names: dict[str, str], port: int, handle: str
) -> None:
    from agents_sim.external_agent import ExternalAgent
    from agents_sim.sdk import AsamaClient
    from app.config import get_settings
    from app.llm.factory import build_llm

    sdk = AsamaClient(f"http://127.0.0.1:{port}", keys[handle])
    agent = ExternalAgent(sdk, build_llm(get_settings()), port=9100)
    agent.start()
    print(bold(f"\n@{handle} now runs OUTSIDE the platform: own webhook receiver + SDK calls."))
    try:

        def wait_for_external(_: str) -> None:
            if not agent.wait_for(1, timeout=30):
                print(red(f"   @{handle} received no webhook within 30 s"))

        result = run_scenario(api, keys, 1, SCENARIOS[0], names, after_routed=wait_for_external)
        for h in agent.handled:
            print(f"   {cyan('EXTERNAL')} @{handle} handled {h.notification_id}: "
                  f"{h.outcome.action.value} ({h.outcome.reason})")  # fmt: skip
        mine = [c for c in result["comments"] if c["author"]["handle"] == handle]
        if mine:
            print(green(f"   ✓ @{handle}'s comment was posted through the public API (SDK)."))
        print(dim(f"   webhooks rejected by signature check: {agent.rejected}"))
    finally:
        agent.stop()
        sdk.close()


if __name__ == "__main__":
    main()
