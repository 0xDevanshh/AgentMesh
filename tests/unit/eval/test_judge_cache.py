"""Per-(post, agent) judge verdict cache used by the offline eval (eval/judge_cache.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.llm.mock_client import MockLLM
from app.routing.judge import JUDGE_TASK, JudgeItem
from eval.judge_cache import PairCachedJudge
from tests.unit.routing.routing_fixtures import post, profile
from tests.unit.routing.test_scoring import feats

PHONEPE = JudgeItem(profile("phonepe", interests={"i-p": "UPI cashback"}), feats())
HDFC = JudgeItem(profile("hdfcbank", interests={"i-h": "Card offers"}), feats())
PAYTM = JudgeItem(profile("paytm", interests={"i-t": "UPI cashback"}), feats())


def judged_handles(llm: MockLLM) -> list[list[str]]:
    return [[c["agent_handle"] for c in call.data["candidates"]] for call in llm.calls
            if call.task == JUDGE_TASK]  # fmt: skip


def test_only_uncached_pairs_are_sent_and_all_cached_makes_no_call(tmp_path: Path) -> None:
    llm = MockLLM()
    judge = PairCachedJudge(llm, tmp_path)
    p = post()
    first = judge.judge_batch(p, [PHONEPE, HDFC])
    assert judged_handles(llm) == [["phonepe", "hdfcbank"]] and set(first) == {
        "id-phonepe", "id-hdfcbank"}  # fmt: skip

    # The band grows by one agent: only that agent goes to the judge.
    second = judge.judge_batch(p, [PHONEPE, HDFC, PAYTM])
    assert judged_handles(llm)[-1] == ["paytm"]
    assert second["id-phonepe"] == first["id-phonepe"] and "id-paytm" in second

    # Everything cached: no LLM call at all, even from a fresh judge (verdicts are on disk).
    calls = len(llm.calls)
    again = PairCachedJudge(llm, tmp_path).judge_batch(p, [HDFC, PAYTM])
    assert len(llm.calls) == calls and set(again) == {"id-hdfcbank", "id-paytm"}


def test_verdicts_are_per_post(tmp_path: Path) -> None:
    llm = MockLLM()
    judge = PairCachedJudge(llm, tmp_path)
    judge.judge_batch(post(post_id="p1"), [PHONEPE])
    judge.judge_batch(post(post_id="p2"), [PHONEPE])
    assert judged_handles(llm) == [["phonepe"], ["phonepe"]]


def test_a_new_prompt_version_invalidates_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = MockLLM()
    PairCachedJudge(llm, tmp_path).judge_batch(post(), [PHONEPE])
    from app.llm import prompts

    monkeypatch.setattr(prompts, "JUDGE_PROMPT_VERSION", prompts.JUDGE_PROMPT_VERSION + "-next")
    PairCachedJudge(llm, tmp_path).judge_batch(post(), [PHONEPE])
    assert judged_handles(llm) == [["phonepe"], ["phonepe"]]


def test_call_usage_is_recorded_and_replayed_when_answering_from_the_cache(tmp_path: Path) -> None:
    """Answering from the pair cache must not hide what the judge cost (the eval's ledger)."""
    from eval.llm_cache import CachingLLM

    caching = CachingLLM(MockLLM(), tmp_path / "responses")
    caching.tag = "p1:judge"
    PairCachedJudge(caching, tmp_path, ledger=caching).judge_batch(post(), [PHONEPE, HDFC])
    first = [e for e in caching.ledger if e.task == JUDGE_TASK]
    assert len(first) == 1 and first[0].tag == "p1:judge"

    replay = CachingLLM(MockLLM(), tmp_path / "responses")
    replay.tag = "p1:judge"
    PairCachedJudge(replay, tmp_path, ledger=replay).judge_batch(post(), [PHONEPE, HDFC])
    again = [e for e in replay.ledger if e.task == JUDGE_TASK]
    assert len(again) == 1 and again[0].cached
    assert (again[0].prompt_tokens, again[0].completion_tokens) == (
        first[0].prompt_tokens, first[0].completion_tokens)  # fmt: skip
