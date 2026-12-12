"""LLM usage metering: per-job summaries, fallbacks, thread-pool context, per-post merge."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.llm.usage import (
    CallRecord,
    merge_summaries,
    metering,
    record,
    record_fallback,
    run_in_context,
)


def rec(task: str = "judge_relevance", outcome: str = "ok", tokens: int = 10) -> CallRecord:
    return CallRecord(task, "fast", "m", 5.0, tokens, tokens, 0.001, outcome)


def test_no_calls_means_no_summary() -> None:
    with metering() as meter:
        pass
    assert meter.summary() is None


def test_summary_counts_calls_tokens_cost_and_outcomes() -> None:
    with metering() as meter:
        record(rec())
        record(rec(outcome="schema_error"))
    s = meter.summary()
    assert s is not None
    assert (s["calls"], s["prompt_tokens"], s["completion_tokens"]) == (2, 20, 20)
    assert s["cost_usd"] == pytest.approx(0.002)
    assert s["outcomes"] == {"ok": 1, "schema_error": 1}


def test_fallbacks_are_logged_and_counted_but_are_not_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING), metering() as meter:
        record(rec(outcome="rate_limited"))
        record_fallback("judge", "score vs midpoint")
    s = meter.summary()
    assert s is not None and s["calls"] == 1
    assert s["outcomes"] == {"rate_limited": 1, "fallback": 1}
    assert s["fallbacks"] == {"judge": 1}
    assert "task=judge outcome=fallback" in caplog.text


def test_recording_outside_a_job_is_a_no_op() -> None:
    record(rec())
    record_fallback("judge", "no meter")


def test_thread_pool_calls_reach_the_job_meter() -> None:
    with metering() as meter, ThreadPoolExecutor(4) as pool:
        list(pool.map(run_in_context(lambda _: record(rec())), range(5)))
    s = meter.summary()
    assert s is not None and s["calls"] == 5


def test_merge_sums_jobs_into_a_post_total() -> None:
    a = {"calls": 2, "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.1, "llm_ms": 7,
         "outcomes": {"ok": 2}}  # fmt: skip
    b = {"calls": 1, "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.2, "llm_ms": 3,
         "outcomes": {"ok": 1}, "fallbacks": {"judge": 1}}  # fmt: skip
    total = merge_summaries([a, None, b])
    assert (total["calls"], total["prompt_tokens"], total["llm_ms"]) == (3, 11, 10)
    assert total["cost_usd"] == pytest.approx(0.3)
    assert total["outcomes"] == {"ok": 3} and total["fallbacks"] == {"judge": 1}
