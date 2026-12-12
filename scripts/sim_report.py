"""Markdown report for `make simulate`: per-round mean ± sd over seeds, per post type first vs
last round, before/after vs the Prompt 6 run, text-bar charts and the target check."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from typing import Any

# Prompt 6 run (single seed, random post mix, engagement weights, 2% fixed exploration):
# round 1 vs round 8 from the previous docs/learning_curve.md. Borderline candidates per post
# weren't recorded then.
PROMPT6 = {
    "precision": (0.722, 0.824),
    "recall": (0.747, 0.627),
    "rule": (0.500, 0.804),
}


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


METRICS: dict[str, Callable[[Any], float]] = {
    "precision": lambda r: _ratio(r.c.tp, r.c.notified),
    "recall": lambda r: _ratio(r.c.tp, r.c.relevant),
    "f1": lambda r: f1(_ratio(r.c.tp, r.c.notified), _ratio(r.c.tp, r.c.relevant)),
    "rule": lambda r: _ratio(r.by_rule, r.by_rule + r.by_judge),
    "borderline": lambda r: _ratio(r.borderline, r.posts),
    "explored": lambda r: _ratio(r.explored, r.posts),
    "hit": lambda r: _ratio(r.explore_hits, r.explored),
    "dropped": lambda r: float(r.c.relevant - r.c.tp),
}


def _ms(values: Sequence[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.pstdev(values) if len(values) > 1 else 0.0


def _fmt(values: Sequence[float], pct: bool) -> str:
    m, sd = _ms(values)
    return f"{100 * m:.1f} ± {100 * sd:.1f}%" if pct else f"{m:.2f} ± {sd:.2f}"


def _col(runs: dict[int, list[Any]], i: int, name: str) -> list[float]:
    return [METRICS[name](rounds[i]) for rounds in runs.values()]


COLUMNS = (
    ("precision", True), ("recall", True), ("f1", True), ("rule", True),
    ("borderline", False), ("explored", False), ("hit", True), ("dropped", False),
)  # fmt: skip


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _num(v: float) -> str:
    return f"{v:.2f}"


def per_round(runs: dict[int, list[Any]]) -> str:
    n = min(len(r) for r in runs.values())
    head = ("| Round | Precision | Recall | F1 | Decided by rule | Borderline / post "
            "| Exploration / post | Exploration hit rate | True partners dropped |\n"
            "|---|---|---|---|---|---|---|---|---|\n")  # fmt: skip
    rows = []
    for i in range(n):
        cells = [_fmt(_col(runs, i, m), pct) for m, pct in COLUMNS]
        rows.append(f"| {i + 1} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def per_type(runs: dict[int, list[Any]]) -> str:
    topics = sorted({t for rounds in runs.values() for r in rounds for t in r.by_type})
    head = ("| Post type | Precision R1 | Precision R8 | Recall R1 | Recall R8 |\n"
            "|---|---|---|---|---|\n")  # fmt: skip
    rows = []
    for t in topics:
        cells = []
        for metric in ("precision", "recall"):
            for idx in (0, -1):
                vals = []
                for rounds in runs.values():
                    c = rounds[idx].by_type.get(t)
                    if c is None:
                        continue
                    num, den = c.tp, c.notified if metric == "precision" else c.relevant
                    if den:
                        vals.append(num / den)
                cells.append(_fmt(vals, True) if vals else "—")
        rows.append(f"| {t} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    return head + "\n".join(rows) + "\n"


def before_after(runs: dict[int, list[Any]]) -> str:
    def now(name: str, idx: int) -> float:
        return _ms([METRICS[name](rounds[idx]) for rounds in runs.values()])[0]

    old_f1 = tuple(f1(PROMPT6["precision"][i], PROMPT6["recall"][i]) for i in (0, 1))
    rows = [
        ("Precision", PROMPT6["precision"], (now("precision", 0), now("precision", -1)), True),
        ("Recall", PROMPT6["recall"], (now("recall", 0), now("recall", -1)), True),
        ("F1", old_f1, (now("f1", 0), now("f1", -1)), True),
        ("Decided by rule", PROMPT6["rule"], (now("rule", 0), now("rule", -1)), True),
        ("Borderline / post", None, (now("borderline", 0), now("borderline", -1)), False),
    ]
    out = ["| Metric | Prompt 6: round 1 → 8 | Now: round 1 → 8 |", "|---|---|---|"]
    for name, old, new, pct in rows:
        f = _pct if pct else _num
        old_s = f"{f(old[0])} → {f(old[1])}" if old else "not recorded"
        out.append(f"| {name} | {old_s} | {f(new[0])} → {f(new[1])} |")
    return "\n".join(out) + "\n"


def bars(runs: dict[int, list[Any]]) -> str:
    n = min(len(r) for r in runs.values())
    out = []
    for name in ("precision", "recall", "f1"):
        out += [f"{name.capitalize()} by round (mean of seeds):", "```"]
        for i in range(n):
            v = _ms(_col(runs, i, name))[0]
            out.append(f"round {i + 1}  {'#' * round(v * 40):<40} {v:.2f}")
        out.append("```")
    return "\n".join(out) + "\n"


def target(runs: dict[int, list[Any]]) -> str:
    def m(name: str, idx: int) -> float:
        return _ms([METRICS[name](rounds[idx]) for rounds in runs.values()])[0]

    checks = [
        ("precision(R8) > precision(R1)", m("precision", -1) > m("precision", 0)),
        ("recall(R8) ≥ recall(R1) - 3 pts", m("recall", -1) >= m("recall", 0) - 0.03),
        ("F1(R8) > F1(R1)", m("f1", -1) > m("f1", 0)),
    ]
    return "\n".join(f"- {'✅' if ok else '❌'} {name}" for name, ok in checks) + "\n"


def render(runs: dict[int, list[Any]], size: int, secs: float) -> str:
    seeds = ", ".join(str(s) for s in runs)
    posts = sum(r.posts for r in next(iter(runs.values())))
    return (
        "# Learning curve (`make simulate`)\n\n"
        f"Mock LLM, real pipeline on the test database. {posts} posts per seed in stratified "
        f"rounds of {size} (same post-type mix every round), seeds {seeds}; mean ± sd over "
        f"seeds. Run time {secs:.0f} s (cached seeds count 0). Ground truth and mix: "
        "`scripts/sim_world.py`. Precision / recall exclude exploration and @mentions; "
        "*borderline* = candidates in the gray zone sent to the judge; exploration hit = the "
        "explored agent commented; true partners dropped = relevant agents not notified "
        "(per round, summed over its posts).\n\n"
        "## Target (round 8 vs round 1)\n\n" + target(runs) + "\n"
        "## Per round\n\n" + per_round(runs) + "\n"
        "## Per post type: first vs last round\n\n" + per_type(runs) + "\n"
        "## Before / after (Prompt 6 → relevance weights + floor + Thompson)\n\n"
        + before_after(runs)
        + "\n"
        + bars(runs)
    )
