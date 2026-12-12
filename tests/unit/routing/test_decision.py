from __future__ import annotations

from app.enums import CandidateSource, Decision, DecisionStage
from app.llm.base import LLMError
from app.routing.candidates import Candidate
from app.routing.decision import DecisionConfig, Scored, decide
from app.routing.judge import JudgeVerdict
from app.routing.scoring import Score
from tests.unit.routing.routing_fixtures import profile
from tests.unit.routing.test_scoring import feats

CFG = DecisionConfig(notify_threshold=0.45, drop_threshold=0.15, judge_max_calls=2, max_per_post=3)
YES = JudgeVerdict(relevant=True, confidence=0.8, reason="tie-in", suggested_angle="stack it")
NO = JudgeVerdict(relevant=False, confidence=0.7, reason="no tie-in")


def mk(
    name: str, total: float, *, mention: bool = False, recent: int = 0, offset: float = 0.0
) -> Scored:
    sources = {CandidateSource.MENTION} if mention else {CandidateSource.TAG}
    return Scored(
        Candidate(f"id-{name}", sources),
        profile(name, offset=offset),
        feats(recent_notifications=recent),
        Score(total, {}),
    )


def run(items: list[Scored], judge=lambda s: YES, cfg: DecisionConfig = CFG):  # type: ignore[no-untyped-def]
    stats = decide(items, cfg, judge)
    return {s.candidate.agent_id.removeprefix("id-"): (s.decision, s.stage) for s in items}, stats


def test_threshold_bands() -> None:
    got, stats = run([mk("hi", 0.6), mk("lo", 0.1), mk("mid", 0.3)])
    assert got["hi"] == (Decision.NOTIFY, DecisionStage.RULE)
    assert got["lo"] == (Decision.DROP, DecisionStage.RULE)
    assert got["mid"] == (Decision.NOTIFY, DecisionStage.JUDGE)
    assert stats.judge_calls == 1


def test_judge_no_drops() -> None:
    got, _ = run([mk("mid", 0.3)], judge=lambda s: NO)
    assert got["mid"] == (Decision.DROP, DecisionStage.JUDGE)


def test_judge_cap_falls_back_to_midpoint_for_lowest_scores() -> None:
    items = [mk("a", 0.40), mk("b", 0.35), mk("c", 0.31), mk("d", 0.29)]  # midpoint 0.30
    got, stats = run(items, judge=lambda s: NO)
    assert stats.judge_calls == 2  # the two best gray-zone candidates
    assert got["a"][1] is DecisionStage.JUDGE and got["b"][1] is DecisionStage.JUDGE
    assert got["c"] == (Decision.NOTIFY, DecisionStage.JUDGE_CAP)
    assert got["d"] == (Decision.DROP, DecisionStage.JUDGE_CAP)


def test_judge_failure_falls_back_to_midpoint() -> None:
    def boom(s: Scored) -> JudgeVerdict:
        raise LLMError("timeout")

    items = [mk("a", 0.40), mk("b", 0.2)]
    got, stats = run(items, judge=boom)
    assert got["a"] == (Decision.NOTIFY, DecisionStage.JUDGE_FALLBACK)
    assert got["b"] == (Decision.DROP, DecisionStage.JUDGE_FALLBACK)
    assert stats.judge_errors == 2 and items[0].judge_error == "LLMError: timeout"


def test_mentions_bypass_score_budget_and_cap() -> None:
    items = [mk("m", -0.5, mention=True, recent=99)] + [
        mk(f"n{i}", 0.5 + i / 100) for i in range(5)
    ]
    got, _ = run(items)
    assert got["m"] == (Decision.NOTIFY, DecisionStage.MENTION)
    notified = [k for k, (d, _) in got.items() if d is Decision.NOTIFY]
    assert len(notified) == 3  # cap 3 = 1 mention + 2 best others
    assert set(notified) == {"m", "n4", "n3"}
    assert got["n0"] == (Decision.DROP, DecisionStage.POST_CAP)


def test_daily_budget_drops_before_judging() -> None:
    calls: list[str] = []
    got, stats = run([mk("tired", 0.9, recent=30)], judge=lambda s: calls.append("x") or YES)
    assert got["tired"] == (Decision.DROP, DecisionStage.BUDGET)
    assert stats.judge_calls == 0 and calls == []


def test_per_agent_threshold_offset() -> None:
    got, _ = run(
        [mk("picky", 0.5, offset=0.1), mk("eager", 0.12, offset=-0.05)], judge=lambda s: NO
    )
    assert got["picky"][1] is DecisionStage.JUDGE  # 0.5 < 0.55: gray zone
    assert got["eager"][1] is DecisionStage.JUDGE  # 0.12 > 0.10: gray zone
