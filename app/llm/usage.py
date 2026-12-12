"""Per-job LLM usage metering (calls, tokens, estimated cost, outcomes).

The job queue opens a `UsageMeter` around every job (a context variable), every LLMClient call
records into the current meter, and the job's completion statement stores the summary on the
`jobs` row. Per-post usage is the sum over the post's jobs (enrich, route, respond). Thread
pools must run tasks in a copy of the context (`run_in_context`) so their calls are counted.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

R = TypeVar("R")

log = logging.getLogger(__name__)

_CURRENT: contextvars.ContextVar[UsageMeter | None] = contextvars.ContextVar(
    "llm_usage_meter", default=None
)


@dataclass(frozen=True)
class CallRecord:
    task: str
    tier: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    outcome: str  # ok | schema_error | rate_limited | http_error | timeout | refused
    wait_ms: float = 0.0  # time spent waiting for rate-limit capacity (included in latency)


@dataclass
class UsageMeter:
    calls: list[CallRecord] = field(default_factory=list)
    fallbacks: dict[str, int] = field(default_factory=dict)  # task -> deterministic fallbacks
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self.calls.append(record)

    def fallback(self, task: str) -> None:
        with self._lock:
            self.fallbacks[task] = self.fallbacks.get(task, 0) + 1

    def summary(self) -> dict[str, Any] | None:
        """JSON for `jobs.llm_usage`; None when the job made no LLM call."""
        with self._lock:
            calls, fallbacks = list(self.calls), dict(self.fallbacks)
        if not calls and not fallbacks:
            return None
        outcomes: dict[str, int] = {}
        if fallbacks:
            outcomes["fallback"] = sum(fallbacks.values())
        by_task: dict[str, int] = {}
        for c in calls:
            outcomes[c.outcome] = outcomes.get(c.outcome, 0) + 1
            by_task[c.task] = by_task.get(c.task, 0) + 1
        return {
            "calls": len(calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "completion_tokens": sum(c.completion_tokens for c in calls),
            "cost_usd": round(sum(c.cost_usd for c in calls), 6),
            "llm_ms": round(sum(c.latency_ms for c in calls)),
            "rate_limit_wait_ms": round(sum(c.wait_ms for c in calls)),
            "outcomes": outcomes,
            "tasks": by_task,
            "fallbacks": fallbacks,
        }


def current_meter() -> UsageMeter | None:
    return _CURRENT.get()


def record(rec: CallRecord) -> None:
    meter = _CURRENT.get()
    if meter is not None:
        meter.add(rec)


def record_fallback(task: str, reason: str) -> None:
    """A failed LLM step was replaced by deterministic behavior: log it and count it."""
    log.warning("llm call task=%s outcome=fallback reason=%s", task, reason[:200])
    meter = _CURRENT.get()
    if meter is not None:
        meter.fallback(task)


@contextmanager
def metering() -> Iterator[UsageMeter]:
    meter = UsageMeter()
    token = _CURRENT.set(meter)
    try:
        yield meter
    finally:
        _CURRENT.reset(token)


def run_in_context(fn: Callable[..., R]) -> Callable[..., R]:
    """Wrap `fn` so each call runs in a copy of the caller's context (for thread pools)."""
    ctx = contextvars.copy_context()

    def call(*args: Any) -> R:
        return ctx.copy().run(fn, *args)

    return call


def merge_summaries(summaries: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Sum job summaries into one per-post total."""
    total: dict[str, Any] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                             "cost_usd": 0.0, "llm_ms": 0, "rate_limit_wait_ms": 0,
                             "outcomes": {},
                             "fallbacks": {}}  # fmt: skip
    for s in summaries:
        if not s:
            continue
        for k in ("calls", "prompt_tokens", "completion_tokens", "llm_ms", "rate_limit_wait_ms"):
            total[k] += int(s.get(k, 0))
        total["cost_usd"] = round(total["cost_usd"] + float(s.get("cost_usd", 0.0)), 6)
        for outcome, n in (s.get("outcomes") or {}).items():
            total["outcomes"][outcome] = total["outcomes"].get(outcome, 0) + n
        for task, n in (s.get("fallbacks") or {}).items():
            total["fallbacks"][task] = total["fallbacks"].get(task, 0) + n
    return total
