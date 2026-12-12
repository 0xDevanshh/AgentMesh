"""Stage 4 — decision: thresholds, gray-zone LLM judge, budgets and caps.

Order: @mentions notify (stage=mention) -> daily budget used -> drop (budget) ->
score >= notify threshold -> notify (rule); score <= drop threshold -> drop (rule) ->
gray zone, best first: the first `judge_max_calls` go to the judge, the rest (or judge failures)
notify iff score >= midpoint -> per-post cap keeps the highest-scoring notifications.
Per-agent `threshold_offset` shifts both thresholds for that agent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.enums import Decision, DecisionStage
from app.llm.base import LLMError
from app.llm.usage import record_fallback
from app.routing.candidates import Candidate
from app.routing.catalog import CandidateProfile
from app.routing.features import Features
from app.routing.judge import JudgeVerdict
from app.routing.scoring import Score


@dataclass(frozen=True)
class DecisionConfig:
    notify_threshold: float
    drop_threshold: float
    judge_max_calls: int
    max_per_post: int

    def thresholds(self, offset: float) -> tuple[float, float, float]:
        notify = self.notify_threshold + offset
        drop = self.drop_threshold + offset
        return notify, drop, (notify + drop) / 2


@dataclass
class Scored:
    candidate: Candidate
    profile: CandidateProfile
    features: Features
    score: Score
    decision: Decision | None = None
    stage: DecisionStage | None = None
    verdict: JudgeVerdict | None = None
    judge_error: str | None = None

    @property
    def total(self) -> float:
        return self.score.total

    def set(self, decision: Decision, stage: DecisionStage) -> None:
        self.decision, self.stage = decision, stage


JudgeFn = Callable[[Scored], JudgeVerdict]


@dataclass(frozen=True)
class DecisionStats:
    judge_calls: int
    judge_errors: int


def decide(scored: list[Scored], cfg: DecisionConfig, judge: JudgeFn) -> DecisionStats:
    """Set decision + stage on every Scored (mutates in place)."""
    gray: list[Scored] = []
    for s in scored:
        notify_t, drop_t, _ = cfg.thresholds(s.profile.threshold_offset)
        if s.candidate.mentioned:
            s.set(Decision.NOTIFY, DecisionStage.MENTION)
        elif s.features.recent_notifications >= s.features.daily_budget:
            s.set(Decision.DROP, DecisionStage.BUDGET)
        elif s.total >= notify_t:
            s.set(Decision.NOTIFY, DecisionStage.RULE)
        elif s.total <= drop_t:
            s.set(Decision.DROP, DecisionStage.RULE)
        else:
            gray.append(s)

    calls = errors = 0
    for s in sorted(gray, key=lambda x: -x.total):
        _, _, midpoint = cfg.thresholds(s.profile.threshold_offset)
        by_midpoint = Decision.NOTIFY if s.total >= midpoint else Decision.DROP
        if calls >= cfg.judge_max_calls:
            s.set(by_midpoint, DecisionStage.JUDGE_CAP)
            continue
        calls += 1
        try:
            s.verdict = judge(s)
        except LLMError as exc:
            errors += 1
            s.judge_error = f"{type(exc).__name__}: {exc}"[:200]
            record_fallback("judge", f"score vs midpoint ({s.judge_error})")
            s.set(by_midpoint, DecisionStage.JUDGE_FALLBACK)
            continue
        s.set(Decision.NOTIFY if s.verdict.relevant else Decision.DROP, DecisionStage.JUDGE)

    _apply_post_cap(scored, cfg.max_per_post)
    return DecisionStats(judge_calls=calls, judge_errors=errors)


def _apply_post_cap(scored: list[Scored], cap: int) -> None:
    """Mentions always go out; other notifications fill the remaining slots by score."""
    mentions = sum(1 for s in scored if s.stage is DecisionStage.MENTION)
    others = sorted(
        (
            s
            for s in scored
            if s.decision is Decision.NOTIFY and s.stage is not DecisionStage.MENTION
        ),
        key=lambda x: -x.total,
    )
    for s in others[max(0, cap - mentions) :]:
        s.set(Decision.DROP, DecisionStage.POST_CAP)
