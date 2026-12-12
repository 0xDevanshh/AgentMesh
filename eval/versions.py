"""Label versions (v1 pre-registered, v2 revised) and the before/after comparison for RESULTS.md.

Every results row carries `labels` (the current set, v2) and `labels_v1`. A frozen earlier run
(`eval/results_before.json`, git-ignored like every eval JSON) is re-scored against the SAME label
sets by post id, so a before/after row differs only by what the system did.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

V1, V2 = "labels_v1", "labels"
VERSION_NAMES = {V1: "v1 (pre-registered)", V2: "v2 (revised after reviewing label disputes)"}
SHORT = {V1: "v1", V2: "v2"}
Compute = Callable[[dict[str, Any], str], dict[str, Any]]


def relabel(res: dict[str, Any], key: str) -> dict[str, Any]:
    """A copy of `res` whose rows score against label set `key` (falls back to `labels`)."""
    return {**res, "posts": [{**p, "labels": p.get(key, p["labels"])} for p in res["posts"]]}


def has_v1(res: dict[str, Any]) -> bool:
    return all(V1 in p for p in res["posts"])


def label_changes(posts: list[dict[str, Any]]) -> list[str]:
    """Markdown rows for every (post, agent) whose label differs between v1 and v2."""
    rows = []
    for p in posts:
        old, new = p.get(V1, p["labels"]), p["labels"]
        for h in sorted(set(old) | set(new)):
            if old.get(h) != new.get(h):
                rows.append(f"| {p['id']} | {p['author']} | {h} | {old.get(h)} | {new.get(h)} |")
    return rows


def strategy_rows(strategies: dict[str, dict[str, Any]]) -> list[str]:
    head = [
        "| Strategy | Precision | Recall | F1 | Spam rate | Notif./post | LLM calls/post "
        "| Tokens/post | Cost/post | p50 / p95 ms (excl. LLM) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    return head + [
        f"| {s['name']} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.3f} "
        f"| {s['spam_rate']:.1%} | {s['notifications_per_post']:.2f} | {s['calls']:.2f} "
        f"| {s['tokens']:.0f} | ${s['cost']:.5f} | {s['p50_ms']:.2f} / {s['p95_ms']:.2f} |"
        for s in strategies.values()
    ]


def before_after(
    before: dict[str, Any] | None, after: dict[str, Any], compute: Compute
) -> list[str]:
    """Strategy 5 (cold) and warm, before vs after, under both label sets."""
    if before is None:
        return ["_No earlier run saved (`eval/results_before.json`): nothing to compare._"]
    after = {**after, "posts": [p for p in after["posts"] if not p.get("pending")]}
    labels = {p["id"]: p for p in after["posts"]}
    shared = [p for p in before["posts"] if p["id"] in labels]
    before = {**before, "posts": [{**p, V1: labels[p["id"]].get(V1, labels[p["id"]]["labels"]),
                                   V2: labels[p["id"]]["labels"]} for p in shared]}  # fmt: skip
    out = [
        "| Labels | Run | Strategy | Precision | Recall | F1 | Spam rate | Notif./post "
        "| Judge calls/post |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in (V1, V2):
        for run_name, res in (("before", before), ("after", after)):
            m = compute(res, key)
            for skey, name in (("s5", "5 cold"), ("warm", "5 warm")):
                s = m["strategies"].get(skey) if skey == "s5" else m.get("warm")
                if s is None:
                    continue
                judges = sum(p[skey]["judge_calls"] for p in res["posts"]) / len(res["posts"])
                out.append(
                    f"| {SHORT[key]} | {run_name} "
                    f"| {name} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.3f} "
                    f"| {s['spam_rate']:.1%} | {s['notifications_per_post']:.2f} | {judges:.2f} |"
                )
    flips = []
    for p in before["posts"]:
        a = labels[p["id"]]
        gained = sorted(set(a["s5"]["notified"]) - set(p["s5"]["notified"]))
        lost = sorted(set(p["s5"]["notified"]) - set(a["s5"]["notified"]))
        lab = a["labels"]
        flips += [f"{p['id']} +{h} ({lab.get(h)})" for h in gained]
        flips += [f"{p['id']} -{h} ({lab.get(h)})" for h in lost]
    out += [
        "",
        "Strategy-5 decisions that changed (+ notified only after, - only before; v2 label in "
        "brackets): " + (", ".join(flips) if flips else "none") + ".",
    ]
    return out
