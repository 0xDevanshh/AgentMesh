"""Held-out section of eval/RESULTS.md: the frozen system on 20 posts labeled before any run.

The section lives between HELDOUT markers so the main report can re-render around it, and it is
written either from `results_heldout.json` (a finished run) or as a pending note with the planned
token count.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.versions import strategy_rows

HELDOUT_START, HELDOUT_END = "<!-- heldout:start -->", "<!-- heldout:end -->"
ANCHOR = "## Stage recall"
TITLE = "## Held-out set (20 new posts, labeled before any run; system frozen at `eval-freeze`)"


def extract(md: str) -> str | None:
    """The held-out block (markers included) of an existing report, if any."""
    if HELDOUT_START in md and HELDOUT_END in md:
        body = md.split(HELDOUT_START, 1)[1].split(HELDOUT_END, 1)[0]
        return f"{HELDOUT_START}{body}{HELDOUT_END}"
    return None


def splice(md: str, block: str) -> str:
    """Replace the held-out block, or insert it before the stage-recall section."""
    old = extract(md)
    if old is not None:
        return md.replace(old, block)
    if ANCHOR in md:
        head, tail = md.split(ANCHOR, 1)
        return f"{head}{block}\n\n{ANCHOR}{tail}"
    return f"{md.rstrip()}\n\n{block}\n"


def pending_block(calls: int, typical: float, upper: int) -> str:
    return "\n".join([
        HELDOUT_START, TITLE, "",
        "`eval/heldout.jsonl` is committed (\"eval: held-out set, labeled before any run\"). "
        "**Groq results pending:** the run needs "
        f"{calls} uncached calls, about {typical:,.0f} tokens (at most {upper:,}), which did not "
        "fit in the remaining daily quota. Run `python -m eval.run_eval --heldout`.",
        HELDOUT_END,
    ])  # fmt: skip


def result_block(res: dict[str, Any], main: dict[str, Any] | None) -> str:
    from eval.report import compute, failures  # report imports this module

    m = compute(res)
    s = m["strategies"]
    posts = res["posts"]
    must = sum(v == "must" for p in posts for v in p["labels"].values())
    lines = [
        HELDOUT_START, TITLE, "",
        f"{len(posts)} posts, {must} `must` pairs, v2 labeling policy, scored exactly like the "
        "main set (strategy 1's threshold is again tuned on this set, its best case). Same Groq "
        "models and settings; no system change was made after seeing these numbers.", "",
        *strategy_rows(s), "",
    ]  # fmt: skip
    if main is not None:
        ms = main["strategies"]
        lines += [
            "| Strategy 5 | Precision | Recall | F1 | Spam rate |", "|---|---|---|---|---|",
            _cmp("Main set (61 posts, v2)", ms["s5"]), _cmp("Held-out (20 posts)", s["s5"]), "",
        ]  # fmt: skip
    misses, fps = failures(posts)
    lines += [f"**Strategy 5 misses ({len(misses)}):**", "", *_table(misses), ""]
    lines += [f"**Strategy 5 false positives ({len(fps)}):**", "", *_table(fps), HELDOUT_END]
    return "\n".join(lines)


def _cmp(name: str, s: dict[str, Any]) -> str:
    return (f"| {name} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.3f} "
            f"| {s['spam_rate']:.1%} |")  # fmt: skip


def _table(rows: list[str]) -> list[str]:
    if not rows:
        return ["_none_"]
    head = ["| Post | Author | Agent | Stage (score) | Diagnosis (engine reason or judge reason) |",
            "|---|---|---|---|---|"]  # fmt: skip
    return head + rows


def write(here: Path, block: str) -> Path:
    path = here / "RESULTS.md"
    path.write_text(splice(path.read_text(), block))
    return path


def main_metrics(here: Path) -> dict[str, Any] | None:
    from eval.report import compute

    p = here / "results.json"
    return compute(json.loads(p.read_text())) if p.exists() else None
