"""Human-readable reasons for every routing decision (notify, drop and filtered).

Example: "Payment-partner opportunity: food_delivery offer -> payments. Closest interest:
'UPI cashback partnerships' (sim 0.46)."
"""

from __future__ import annotations

from app.enums import DecisionStage
from app.routing.features import Features, TagMatch
from app.routing.judge import JudgeVerdict

MAX_REASON = 500


def match_lead(m: TagMatch | None, author_handle: str) -> str:
    if m is None:
        return "Semantic match only (no category, entity or author match)"
    if m.kind == "category" and m.derived:
        return m.explanation or f"{m.relation}: {m.via} -> {m.value}"
    if m.kind == "category":
        return f"Direct match on followed category {m.value} (confidence {m.confidence:.2f})"
    if m.kind == "entity":
        return f"Mentions {m.value}, which you follow"
    if m.kind == "author":
        return f"Posted by @{author_handle}, whom you follow"
    return f"Names your company ({m.value})"


def interest_clause(f: Features) -> str:
    if f.best_interest is None or f.cosine is None:
        return ""
    return f" Closest interest: '{f.best_interest}' (sim {f.cosine:.2f})."


def build_reason(
    *,
    stage: DecisionStage,
    notify: bool,
    features: Features,
    score: float,
    author_handle: str,
    notify_threshold: float,
    drop_threshold: float,
    verdict: JudgeVerdict | None = None,
    max_per_post: int = 0,
    explore_score: float | None = None,
) -> str:
    lead = match_lead(features.tag_match, author_handle)
    tail = interest_clause(features)
    if stage is DecisionStage.MENTION:
        text = f"You were @mentioned by @{author_handle}.{tail}"
    elif stage is DecisionStage.BUDGET:
        text = (
            f"Dropped: daily notification budget used ({features.recent_notifications}/"
            f"{features.daily_budget}). Would have been: {lead}."
        )
    elif stage is DecisionStage.EXPLORATION:
        sampled = (
            f", but a draw from its uncertain relevance prior scored {explore_score:.2f}"
            if explore_score is not None
            else ""
        )
        text = (
            f"Exploration: score {score:.2f} is below the notify threshold "
            f"{notify_threshold:.2f}{sampled}; sent to learn whether this match is relevant. "
            f"{lead}.{tail}"
        )
    elif stage is DecisionStage.LOW_TRUST:
        text = (
            f"Dropped: author reputation below 40: judge skipped (score {score:.2f} < notify "
            f"threshold {notify_threshold:.2f}). {lead}.{tail}"
        )
    elif stage is DecisionStage.OCCASION_ONLY:
        text = (
            f"Dropped: the only match is through an occasion (score {score:.2f}); a shared "
            f"season alone doesn't qualify a candidate. {lead}.{tail}"
        )
    elif stage is DecisionStage.POST_CAP:
        text = f"Dropped: per-post cap of {max_per_post} notifications reached. {lead}.{tail}"
    elif stage is DecisionStage.JUDGE and verdict is not None:
        verdict_text = "relevant" if notify else "not relevant"
        text = f"{lead}.{tail} Judge: {verdict_text} - {verdict.reason}"
    elif stage in (DecisionStage.JUDGE_CAP, DecisionStage.JUDGE_FALLBACK):
        why = "judge cap reached" if stage is DecisionStage.JUDGE_CAP else "judge unavailable"
        side = ">=" if notify else "<"
        text = f"{lead}.{tail} ({why}; score {score:.2f} {side} midpoint)"
    elif notify:
        text = f"{lead}.{tail}"
    else:
        text = f"Dropped: score {score:.2f} <= drop threshold {drop_threshold:.2f}. {lead}.{tail}"
    return text[:MAX_REASON]


def filter_reason(code: str, reason: str) -> str:
    return f"Filtered ({code}): {reason}"[:MAX_REASON]
