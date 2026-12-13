"""eval/results.json -> eval/RESULTS.md (all numbers computed here, from the saved results).

Hand-written analysis (label disputes, investigations, "what this shows") lives between the
NOTES markers and survives re-rendering.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from eval import heldout
from eval.metrics import Tally, best_threshold, percentile, tally
from eval.throughput import colocated_lines
from eval.versions import (
    V1,
    V2,
    VERSION_NAMES,
    before_after,
    has_v1,
    label_changes,
    relabel,
    strategy_rows,
)

NOTES_START, NOTES_END = "<!-- notes:start -->", "<!-- notes:end -->"
# Hand-written "How to read these numbers" block under the title; kept across re-renders.
HOWTO_START, HOWTO_END = "<!-- howto:start -->", "<!-- howto:end -->"


def keep_howto(md: str, old: str | None) -> str:
    """Re-insert the hand-written block from the previous report right after the title."""
    if not old or HOWTO_START not in old or HOWTO_END not in old:
        return md
    block = HOWTO_START + old.split(HOWTO_START, 1)[1].split(HOWTO_END, 1)[0] + HOWTO_END
    title, _, rest = md.partition("\n\n")
    return f"{title}\n\n{block}\n\n{rest}"


STRATEGIES = [
    ("s1", "1 Embedding only (best-F1 threshold, tuned on this set)", ()),
    ("s2", "2 Tags only (direct categories, no graph)", ("enrich",)),
    ("s3", "3 Tags + relationship graph", ("enrich",)),
    ("s4", "4 Full funnel, no judge (gray band: score >= midpoint)", ("enrich",)),
    ("s5", "5 Full funnel + batched LLM judge (production)", ("enrich", "judge")),
    # The guide's pipeline (eval/guide_baseline.py); shown only once it has run on every post.
    (
        "sR",
        "R Guide pipeline: ANN top-50, LLM relevance score >= 0.75, <= 5 (no graph, no "
        "competitor rule)",
        ("guide",),
    ),
]


def _usage(ledger: list[dict[str, Any]], phases: tuple[str, ...], n_posts: int,
           ids: set[str] | None = None) -> dict[str, float]:  # fmt: skip
    rows = [r for r in ledger if r["tag"].split(":", 1)[-1] in phases
            and (ids is None or r["tag"].split(":", 1)[0] in ids)]  # fmt: skip
    tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    return {
        "calls": len(rows) / n_posts,
        "tokens": tokens / n_posts,
        "cost": sum(r["cost_usd"] for r in rows) / n_posts,
    }


def judged(posts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Posts whose strategy-5 judge verdicts exist (a cached-only run marks the rest pending)."""
    return [p for p in posts if not p.get("pending")]


def compute(res: dict[str, Any], key: str = V2) -> dict[str, Any]:
    """Strategy metrics scored against label set `key` (v2 = `labels`, v1 = `labels_v1`)."""
    res = relabel(res, key)
    posts = res["posts"]
    n = len(posts)
    t1, tal1 = best_threshold([(p["labels"], p["s1"]["scores"]) for p in posts])
    out: dict[str, Any] = {"threshold_s1": t1, "strategies": {}}
    for key, name, phases in STRATEGIES:
        if key == "sR" and not all("sR" in p for p in posts):
            continue
        if key == "s1":
            t: Tally = tal1
        else:
            rows = judged(posts) if key == "s5" else posts
            t = tally([(p["labels"], p[key]["notified"]) for p in rows])
        rows = judged(posts) if key == "s5" else posts
        lat = [p[key]["latency_ms"] for p in rows]
        if key == "s5" and len(rows) < n:
            name = f"{name} — {len(rows)} of {n} posts judged, rest pending"
        use = _usage(res["ledger"], phases, max(len(rows), 1), {p["id"] for p in rows})
        out["strategies"][key] = {
            "name": name, **t.as_dict(), **use,
            "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
        }  # fmt: skip
    if all("warm" in p for p in posts):
        t = tally([(p["labels"], p["warm"]["notified"]) for p in posts])
        lat = [p["warm"]["latency_ms"] for p in posts]
        out["warm"] = {**t.as_dict(), **_usage(res["ledger"], ("enrich", "judge_warm"), n),
                       "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95)}  # fmt: skip
    return out


def stage_recall(posts: list[dict[str, Any]], key: str = "s5") -> tuple[list[int], list[str]]:
    counts = [0, 0, 0, 0, 0]  # must pairs, candidate, filters, band, final
    lost: list[str] = []
    for p in judged(posts):
        for h, lab in p["labels"].items():
            if lab != "must":
                continue
            counts[0] += 1
            o = p[key]["agents"].get(h)
            steps = _survival(o)
            for i, ok in enumerate(steps, 1):
                counts[i] += ok
            if not steps[0]:
                lost.append(f"{p['id']} {h}")
    return counts, lost


def _survival(o: dict[str, Any] | None) -> tuple[bool, bool, bool, bool]:
    if o is None:
        return False, False, False, False
    passed = o["decision"] != "filtered"
    rule_notify = o["stage"] == "rule" and o["decision"] == "notify"
    band = passed and (o["stage"] in _BAND or rule_notify)
    return True, passed, band, o["decision"] == "notify"


_BAND = ("mention", "judge", "judge_cap", "judge_fallback", "exploration")


def failures(posts: list[dict[str, Any]], key: str = "s5") -> tuple[list[str], list[str]]:
    misses, fps = [], []
    for p in judged(posts):
        got = set(p[key]["notified"])
        for h, lab in sorted(p["labels"].items()):
            o = p[key]["agents"].get(h)
            if lab == "must" and h not in got:
                misses.append(_failure_line(p, h, o))
            if lab == "must_not" and h in got:
                fps.append(_failure_line(p, h, o))
    return misses, fps


def _failure_line(p: dict[str, Any], h: str, o: dict[str, Any] | None) -> str:
    head = f"| {p['id']} | {p['author']} | {h} |"
    if o is None:
        cats = ", ".join(c["name"] for c in p["enrichment"]["categories"]) or "none"
        return f"{head} candidates | never a candidate (post categories: {cats}) |"
    stage = o["stage"] if o["decision"] != "filtered" else "filter"
    why = o["judge_reason"] if o["stage"] == "judge" and o["judge_reason"] else o["reason"]
    return f"{head} {stage} ({o['score']:.2f}) | {_one_line(why)} |"


def _one_line(text: str | None, limit: int = 220) -> str:
    s = " ".join((text or "").split()).replace("|", "/")
    return s if len(s) <= limit else s[: limit - 1] + "…"


def render(res: dict[str, Any], m: dict[str, Any], bench: dict[str, Any] | None,
           notes: str, before: dict[str, Any] | None = None) -> str:  # fmt: skip
    posts, st = res["posts"], m["strategies"]
    lines = [
        "# Routing evaluation results",
        "",
        f"Generated by `make eval` from `eval/results.json` ({len(posts)} labeled posts, "
        f"{sum(len(p['labels']) for p in posts)} post-agent pairs; provider `{res['provider']}`, "
        f"temperature {res['temperature']}). Labels: `eval/dataset.jsonl`, policy in "
        "`eval/LABELING.md`. Precision counts `must` + `ok`; recall is over `must`; spam rate "
        "is the share of notifications that hit `must_not`.",
        "",
    ]
    pending = [p["id"] for p in posts if p.get("pending")]
    if pending:
        lines += [
            f"> **Partial run.** Strategy 5 (the Groq judge) is judged on "
            f"{len(posts) - len(pending)} of {len(posts)} posts; {len(pending)} are **pending** "
            f"(posts from {pending[0]} on whose judge band has no cached verdict yet) "
            "because the Groq free tier's daily token cap was reached; judged posts include "
            "those with no judge band at all. Strategies 1-4 need no "
            "judge call and are complete for all posts. Strategy-5 metrics, stage recall, the "
            "failure analysis and the before/after below cover the judged posts only; the warm "
            "run is pending. `make eval` resumes from the cache.",
            "",
        ]
    lines += [
        "## Strategies (cold start)",
        "",
    ]
    versions = [(V1, compute(res, V1))] if has_v1(res) else []
    for key, mv in [*versions, (V2, m)]:
        lines += [f"### Labels {VERSION_NAMES[key]}", "", *strategy_rows(mv["strategies"]), ""]
    changes = label_changes(posts)
    if versions:
        lines += [
            "**v2 was revised after reviewing the label disputes from the first Groq run**, so v1 "
            "is the pre-registered result. v1 -> v2 changed one rule, in both directions: a card "
            "issuer on a UPI / payment-app cashback offer, and a payment app on a card-issuer "
            "offer, are `ok` instead of `must_not` (RuPay credit cards run on UPI; see "
            f'`eval/LABELING.md`, "v2 revisions"). {len(changes)} labels changed, all '
            "`must_not` -> `ok`, so recall, stage recall and the misses are the same under both "
            "sets; only precision, spam rate and false positives move. The sections below use v2.",
            "",
            "| Post | Author | Agent | v1 | v2 |",
            "|---|---|---|---|---|",
            *changes,
            "",
        ]
    lines += [
        f"Strategy 1's threshold ({m['threshold_s1']:.2f} on the calibrated similarity, v2 "
        "labels) is the "
        "best F1 found by sweeping this very dataset: an optimistic baseline by construction. "
        "It embeds the post text only and makes no LLM call. Strategies 2-5 share one "
        "enrichment call per post. Latency is in-process routing time (no LLM, no database: "
        "the eval uses an in-memory index over the same seed profiles; see Throughput for the "
        "database-backed numbers).",
        "",
        "## Stage recall (strategy 5)",
        "",
    ]
    counts, lost = stage_recall(posts)
    total = counts[0] or 1
    lines += [
        "Share of `must` (post, agent) pairs still alive after each stage.",
        "",
        "| Stage | Surviving | Share |",
        "|---|---|---|",
    ]
    for name, c in zip(("must pairs", "candidate generation", "hard filters",
                        "scoring band (notify or judge)", "final (notified)"), counts,
                       strict=True):  # fmt: skip
        lines.append(f"| {name} | {c} | {c / total:.1%} |")
    if lost:
        lines += ["", "Never a candidate: " + ", ".join(lost) + "."]
    if "warm" in m:
        w, c = m["warm"], st["s5"]
        lines += [
            "",
            "## Warm vs cold (strategy 5)",
            "",
            f"Warm = the priors, author affinities, edge multipliers and threshold offsets "
            f"learned by a fresh simulation run ({res.get('warm_note') or 'make simulate'}), "
            "loaded into the same funnel, same judge.",
            "",
            "| Run | Precision | Recall | F1 | Spam rate | Notif./post | Judge calls/post |",
            "|---|---|---|---|---|---|---|",
            _wc_row("Cold", c, posts, "s5"),
            _wc_row("Warm", w, posts, "warm"),
        ]
        changed = [
            f"{p['id']} {h}: {'+' if h in p['warm']['notified'] else '-'}"
            for p in posts
            for h in sorted(set(p["s5"]["notified"]) ^ set(p["warm"]["notified"]))
        ]
        if changed:
            lines += ["", "Decisions that changed (+ notified only when warm, - only when cold): "
                      + ", ".join(changed) + "."]  # fmt: skip
    lines += [
        "",
        "## Before / after: the graph-expansion and judge-rubric fixes",
        "",
        "Before = the previous complete run (`eval/results_before.json`: strongest expansion path "
        "only, judge shown offer titles); after = this run. Both re-scored on the same labels; "
        "enrichment is the same cached Groq output.",
        "",
        *before_after(before, res, compute),
    ]
    misses, fps = failures(posts)
    lines += [
        "",
        "## Failure analysis (strategy 5)",
        "",
        f"### Misses ({len(misses)} `must` agents not notified)",
        "",
        "| Post | Author | Agent | Stage (score) | Diagnosis (engine reason or judge reason) |",
        "|---|---|---|---|---|",
        *misses,
        "",
        f"### False positives ({len(fps)} `must_not` agents notified)",
        "",
        "| Post | Author | Agent | Stage (score) | Diagnosis (engine reason or judge reason) |",
        "|---|---|---|---|---|",
        *fps,
        "",
        "## Enrichment and moderation (shared by strategies 2-5)",
        "",
        *_enrichment_lines(posts),
        "",
        "## Throughput",
        "",
        *_bench_lines(bench, posts, res["ledger"]),
        "",
        "## LLM usage (Groq)",
        "",
        *_usage_lines(res),
        "",
        NOTES_START,
        notes.strip() or "_Analysis notes go here._",
        NOTES_END,
        "",
    ]
    return "\n".join(lines)


def _wc_row(name: str, s: dict[str, Any], posts: list[dict[str, Any]], key: str) -> str:
    judges = sum(p[key]["judge_calls"] for p in posts) / len(posts)
    return (
        f"| {name} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.3f} | "
        f"{s['spam_rate']:.1%} | {s['notifications_per_post']:.2f} | {judges:.2f} |"
    )


def _enrichment_lines(posts: list[dict[str, Any]]) -> list[str]:
    paths = Counter(p["enrichment"]["path"] for p in posts)
    mods = Counter((p["enrichment"]["moderation"] or {}).get("decision", "none") for p in posts)
    flagged = []
    for p in posts:
        mod = p["enrichment"]["moderation"] or {}
        if mod.get("decision") not in (None, "allow"):
            flagged.append(f"{p['id']} ({mod['decision']}: {', '.join(mod.get('labels', []))})")
    hits = [f"{p['id']} ({', '.join(p['enrichment']['rule_hits'])})" for p in posts
            if p["enrichment"]["rule_hits"]]  # fmt: skip
    out = [f"- Enrichment path: {dict(paths)}.", f"- LLM moderation verdicts: {dict(mods)}."]
    out.append("- Not allowed by the LLM (the eval still routes them, to measure relevance): "
               + (", ".join(flagged) if flagged else "none") + ".")  # fmt: skip
    out.append("- Post-time rule hits: " + (", ".join(hits) if hits else "none") + ".")
    return out


def _bench_lines(bench: dict[str, Any] | None, posts: list[dict[str, Any]],
                 ledger: list[dict[str, Any]]) -> list[str]:  # fmt: skip
    # Measured when each judge response was first fetched (ledger), per post, cold run.
    per_post: dict[str, float] = {}
    for r in ledger:
        post_id, _, phase = r["tag"].partition(":")
        if r["task"] == "judge_relevance" and phase == "judge":
            per_post[post_id] = per_post.get(post_id, 0.0) + r["latency_ms"]
    judge = list(per_post.values())
    out = []
    if bench is None:
        out.append("_Run `make bench` to add the database-backed throughput numbers._")
    else:
        out += [bench["note"], "", "| Workers | Posts/s | p50 post -> routed (ms) | p95 (ms) "
                "| Route job (ms) | of which reads (ms) | in-process (ms) | Deliver job (ms) |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in bench["runs"]:
            jobs = r.get("job_ms", {})
            out.append(f"| {r['workers']} | {r['posts_per_s']:.2f} | {r['p50_ms']:.0f} | "
                       f"{r['p95_ms']:.0f} | {jobs.get('route_post', 0)} | "
                       f"{r['route_db_ms_p50']:.0f} | {r['route_in_process_ms_p50']:.0f} | "
                       f"{jobs.get('deliver_notifications', 0)} |")  # fmt: skip
        out += colocated_lines(bench)
    enrich = _enrich_ms(posts)
    out += [
        "",
        "Measured Groq latency per post in this eval (not in the benchmark above): enrichment "
        f"p50 {percentile(enrich, 50) / 1000:.1f} s / p95 {percentile(enrich, 95) / 1000:.1f} s, "
        f"judge p50 {percentile(judge, 50) / 1000:.1f} s / p95 {percentile(judge, 95) / 1000:.1f}"
        " s (posts with a judge call only; includes rate-limit waits on the free tier).",
    ]
    return out


def _enrich_ms(posts: list[dict[str, Any]]) -> list[float]:
    return [float(p.get("enrich_ms", 0.0)) for p in posts if p.get("enrich_ms")]


def _usage_lines(res: dict[str, Any]) -> list[str]:
    led = res["ledger"]
    by_task: Counter[str] = Counter(r["task"] for r in led)
    tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in led)
    cost = sum(r["cost_usd"] for r in led)
    llm_s = sum(r["latency_ms"] for r in led) / 1000
    wait_s = sum(r["wait_ms"] for r in led) / 1000
    outcomes = Counter(r["outcome"] for r in led)
    return [
        f"- Calls: {len(led)} ({dict(by_task)}); outcomes {dict(outcomes)}.",
        f"- Tokens: {tokens:,}; cost ${cost:.4f} (at the prices in `.env.example`).",
        f"- Time in LLM calls: {llm_s / 60:.1f} min, of which rate-limit waiting "
        f"{wait_s / 60:.1f} min.",
        "- Numbers are as measured when each response was first fetched; cached re-runs "
        "report the same figures and make no calls.",
    ]


def write_report(res: dict[str, Any], here: Path, *, mock: bool) -> str:
    m = compute(res)
    path = here / ("RESULTS.md" if not mock else "RESULTS_mock.md")
    notes = ""
    if path.exists():
        old = path.read_text()
        if NOTES_START in old and NOTES_END in old:
            notes = old.split(NOTES_START, 1)[1].split(NOTES_END, 1)[0]
    bench_path = here / "bench_results.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else None
    before_path = here / "results_before.json"
    before = json.loads(before_path.read_text()) if before_path.exists() and not mock else None
    md = render(res, m, bench, notes, before)
    held = heldout.extract(path.read_text()) if path.exists() else None
    md = keep_howto(md, path.read_text() if path.exists() else None)
    path.write_text(heldout.splice(md, held) if held else md)
    rows = [f"{s['name'][:44]:<44} P {s['precision']:.1%}  R {s['recall']:.1%}  "
            f"F1 {s['f1']:.3f}  spam {s['spam_rate']:.1%}  {s['notifications_per_post']:.2f}/post"
            for s in m["strategies"].values()]  # fmt: skip
    if "warm" in m:
        w = m["warm"]
        rows.append(f"{'5 warm (learned priors)':<44} P {w['precision']:.1%}  R {w['recall']:.1%}  "
                    f"F1 {w['f1']:.3f}  spam {w['spam_rate']:.1%}")  # fmt: skip
    return "\n".join(rows) + f"\n-> {path}"


if __name__ == "__main__":  # re-render without re-running: python -m eval.report
    here = Path(__file__).resolve().parent
    print(write_report(json.loads((here / "results.json").read_text()), here, mock=False))
