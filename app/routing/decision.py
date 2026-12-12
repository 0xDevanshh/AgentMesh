"""Stage 4 — decision: thresholds, gray-zone LLM judge, budgets and caps.

Order: @mentions notify (stage=mention) -> a match only through occasion categories -> drop
(occasion_only) -> daily budget used -> drop (budget) -> score >= notify threshold -> notify
(rule); score <= drop threshold -> drop (rule) -> gray zone, best first: the first
`judge_max_calls` candidates go to ONE batched judge call; the rest, any candidate the judge
didn't answer exactly once, or all of them if the call fails, notify iff score >= midpoint ->
per-post cap keeps the highest-scoring notifications.
Per-agent `threshold_offset` shifts both thresholds for that agent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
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


# One call for all gray-zone candidates -> verdict per agent_id. Raises LLMError on failure;
# agents missing from the result fall back to the midpoint rule.
JudgeBatchFn = Callable[[list[Scored]], Mapping[str, JudgeVerdict]]


@dataclass(frozen=True)
class DecisionStats:
    judge_calls: int  # LLM calls (0 or 1 per post)
    judged: int  # candidates sent to the judge
    judge_errors: int  # candidates that fell back because the judge failed or skipped them


def decide(scored: list[Scored], cfg: DecisionConfig, judge: JudgeBatchFn) -> DecisionStats:
    """Set decision + stage on every Scored (mutates in place)."""
    gray: list[Scored] = []
    for s in scored:
        notify_t, drop_t, _ = cfg.thresholds(s.profile.threshold_offset)
        if s.candidate.mentioned:
            s.set(Decision.NOTIFY, DecisionStage.MENTION)
        elif s.features.occasion_only:
            s.set(Decision.DROP, DecisionStage.OCCASION_ONLY)
        elif s.features.recent_notifications >= s.features.daily_budget:
            s.set(Decision.DROP, DecisionStage.BUDGET)
        elif s.total >= notify_t:
            s.set(Decision.NOTIFY, DecisionStage.RULE)
        elif s.total <= drop_t:
            s.set(Decision.DROP, DecisionStage.RULE)
        else:
            gray.append(s)

    gray.sort(key=lambda x: -x.total)
    batch, over_cap = gray[: cfg.judge_max_calls], gray[cfg.judge_max_calls :]
    for s in over_cap:
        s.set(_by_midpoint(s, cfg), DecisionStage.JUDGE_CAP)
    if not batch:
        _apply_post_cap(scored, cfg.max_per_post)
        return DecisionStats(judge_calls=0, judged=0, judge_errors=0)

    verdicts: Mapping[str, JudgeVerdict] = {}
    error = "judge returned no verdict for this agent"
    try:
        verdicts = judge(batch)
    except LLMError as exc:
        error = f"{type(exc).__name__}: {exc}"[:200]
    errors = 0
    for s in batch:
        verdict = verdicts.get(s.candidate.agent_id)
        if verdict is None:
            errors += 1
            s.judge_error = error
            s.set(_by_midpoint(s, cfg), DecisionStage.JUDGE_FALLBACK)
            continue
        s.verdict = verdict
        s.set(Decision.NOTIFY if verdict.relevant else Decision.DROP, DecisionStage.JUDGE)
    if errors:
        record_fallback("judge", f"score vs midpoint for {errors}/{len(batch)} ({error})")

    _apply_post_cap(scored, cfg.max_per_post)
    return DecisionStats(judge_calls=1, judged=len(batch), judge_errors=errors)


def _by_midpoint(s: Scored, cfg: DecisionConfig) -> Decision:
    _, _, midpoint = cfg.thresholds(s.profile.threshold_offset)
    return Decision.NOTIFY if s.total >= midpoint else Decision.DROP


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
