"""The routing funnel over plain data: candidates -> filters -> features -> score -> decision.

No ORM and no session: the DB-dependent input (recent notification counts) is injected as a
callable, and persistence happens in `app/routing/pipeline.py`. Every candidate, including
filtered and dropped ones, comes back with features, score, decision, stage and reason.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from app.config import Settings
from app.enums import Decision, DecisionStage
from app.feedback.labels import is_awareness
from app.feedback.priors import BetaConfig, sample_value
from app.feedback.signals import beta_config
from app.routing.angles import deterministic_angle
from app.routing.candidates import (
    Candidate,
    CandidateConfig,
    CandidateSet,
    generate_candidates,
)
from app.routing.catalog import AgentCatalog
from app.routing.context import PostContext
from app.routing.decision import DecisionConfig, ExploreFn, Scored, decide
from app.routing.features import LearnedSignals, compute_features
from app.routing.filters import FilterContext, apply_hard_filters, are_competitors
from app.routing.judge import Judge, JudgeItem, JudgeVerdict
from app.routing.reasons import build_reason, filter_reason
from app.routing.scoring import Weights, score
from app.vector.base import OwnerHit, VectorIndex


@dataclass(frozen=True)
class CandidateData:
    """Per-candidate DB inputs, loaded in one batched statement: fatigue counts and the learned
    signals (priors, affinity) for this post."""

    recent: Mapping[str, int]
    signals: LearnedSignals | None = None  # None -> the engine's default (cold start)


# Returns plain fatigue counts (tests, scripts) or CandidateData (the pipeline).
RecentCounts = Callable[[list[str]], "Mapping[str, int] | CandidateData"]


@dataclass(frozen=True)
class EngineConfig:
    top_k: int
    max_candidates: int
    sim_floor: float
    sim_ceil: float
    weights: Weights
    decision: DecisionConfig
    exploration_rate: float = 0.0  # legacy coin flip (only when Thompson is off)
    exploration_seed: int | None = None
    exploration_thompson: bool = False
    declared_min_cosine: float = 1.1  # > 1 = only subscriptions count as declared
    beta: BetaConfig = field(default_factory=BetaConfig)

    @classmethod
    def from_settings(cls, s: Settings) -> EngineConfig:
        return cls(
            top_k=s.ann_top_k,
            max_candidates=s.max_candidates,
            sim_floor=s.sim_floor,
            sim_ceil=s.sim_ceil,
            weights=Weights.from_settings(s),
            decision=DecisionConfig(
                notify_threshold=s.notify_threshold,
                drop_threshold=s.drop_threshold,
                judge_max_calls=s.judge_max_calls_per_post,
                max_per_post=s.max_notifications_per_post,
                explore_max_per_post=s.exploration_max_per_post,
                explore_below_drop=s.exploration_below_drop,
            ),
            exploration_rate=s.exploration_rate,
            exploration_seed=s.exploration_seed,
            exploration_thompson=s.exploration_thompson,
            declared_min_cosine=s.learn_declared_min_cosine,
            beta=beta_config(s),
        )


@dataclass(frozen=True)
class CandidateOutcome:
    agent_id: str
    handle: str
    sources: list[str]
    decision: Decision
    stage: DecisionStage
    score: float
    reason: str
    breakdown: dict[str, Any]  # features + contributions + judge, stored as JSON
    suggested_angle: str | None = None
    edge_key: str | None = None  # graph edge behind the match (edge learning)
    awareness: bool = False  # market / regulatory update, or the author is a competitor

    @property
    def exploration(self) -> bool:
        return self.stage is DecisionStage.EXPLORATION


@dataclass
class Prepared:
    """Output of the DB phase: candidates, filters, features and scores, no decisions yet."""

    cset: CandidateSet
    filtered: dict[str, tuple[str, str]]
    scored: list[Scored]
    latency_ms: dict[str, float]
    elapsed: float  # seconds


@dataclass
class RoutingResult:
    outcomes: list[CandidateOutcome]
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def notified(self) -> list[CandidateOutcome]:
        return [o for o in self.outcomes if o.decision is Decision.NOTIFY]


class RoutingEngine:
    def __init__(self, judge: Judge, signals: LearnedSignals, cfg: EngineConfig) -> None:
        self._judge = judge
        self._signals = signals
        self.cfg = cfg

    def route(
        self,
        post: PostContext,
        catalog: AgentCatalog,
        index: VectorIndex,
        recent_counts: RecentCounts,
        already_notified: set[str] | None = None,
    ) -> RoutingResult:
        """prepare + finish in one go (tests, scripts). The pipeline calls them separately so
        no DB transaction is open during the judge's LLM call."""
        return self.finish(post, self.prepare(post, catalog, index, recent_counts,
                                              already_notified))  # fmt: skip

    def prepare(
        self,
        post: PostContext,
        catalog: AgentCatalog,
        index: VectorIndex,
        recent_counts: RecentCounts,
        already_notified: set[str] | None = None,
    ) -> Prepared:
        """Everything that needs the DB (ANN, exact scores, fatigue counts): no LLM calls."""
        cfg, t = self.cfg, time.perf_counter
        t0 = t()
        cset = generate_candidates(
            post,
            catalog,
            index,
            CandidateConfig(
                top_k=cfg.top_k,
                max_candidates=cfg.max_candidates,
                sim_floor=cfg.sim_floor,
                sim_ceil=cfg.sim_ceil,
                w_semantic=cfg.weights.semantic,
                w_tags=cfg.weights.tags,
            ),
        )
        t_cand = t()

        hits: dict[str, OwnerHit] = {
            c.agent_id: c.ann_hit for c in cset.candidates if c.ann_hit is not None
        }
        missing = [c.agent_id for c in cset.candidates if c.agent_id not in hits]
        hits.update(index.score_owners(post.embedding, missing))

        fctx = FilterContext(now=post.now, already_notified=already_notified or set())
        post_view = post.to_post_view()
        passed: list[Candidate] = []
        filtered: dict[str, tuple[str, str]] = {}
        for c in cset.candidates:
            profile = catalog.get(c.agent_id)
            assert profile is not None  # generate_candidates only yields catalog agents
            res = apply_hard_filters(
                post_view, post.author, profile.view, fctx, mentioned=c.mentioned
            )
            if res.passed:
                passed.append(c)
            else:
                filtered[c.agent_id] = (res.code or "filtered", res.reason or "")
        loaded = recent_counts([c.agent_id for c in passed]) if passed else {}
        data = loaded if isinstance(loaded, CandidateData) else CandidateData(loaded)
        counts = data.recent
        signals = data.signals or self._signals
        t_filter = t()

        scored: list[Scored] = []
        for c in cset.candidates:
            profile = catalog.get(c.agent_id)
            assert profile is not None
            f = compute_features(
                post,
                profile,
                hits.get(c.agent_id),
                recent_notifications=counts.get(c.agent_id, 0),
                mentioned=c.mentioned,
                signals=signals,
                sim_floor=cfg.sim_floor,
                sim_ceil=cfg.sim_ceil,
                declared_min_cosine=cfg.declared_min_cosine,
            )
            scored.append(
                Scored(c, profile, f, score(f, cfg.weights), reach_penalty=post.reach_penalty)
            )
        t_feat = t()
        return Prepared(
            cset=cset,
            filtered=filtered,
            scored=scored,
            latency_ms={
                "candidates": ms(t0, t_cand),
                "filters": ms(t_cand, t_filter),
                "features": ms(t_filter, t_feat),
            },
            elapsed=t_feat - t0,
        )

    def finish(
        self,
        post: PostContext,
        prep: Prepared,
        before_external: Callable[[], None] | None = None,
    ) -> RoutingResult:
        """Decision stage (incl. the one batched judge call): no DB access.

        `before_external` runs once, right before the judge's LLM call, and only if there is
        one: the pipeline ends its read transaction there, so posts that need no judge keep
        their reads and the combined write in one transaction (2 fewer round trips).
        """
        t = time.perf_counter
        t0 = t()
        filtered, scored = prep.filtered, prep.scored
        live = [s for s in scored if s.candidate.agent_id not in filtered]
        judge_time = [0.0]

        def judge_fn(batch: list[Scored]) -> Mapping[str, JudgeVerdict]:
            if before_external is not None:
                before_external()
            start = t()
            try:
                return self._judge.judge_batch(
                    post, [JudgeItem(s.profile, s.features) for s in batch]
                )
            finally:
                judge_time[0] += t() - start

        stats = decide(live, self._decision_cfg(post), judge_fn, self._explore_fn(post))
        for s in scored:
            if s.candidate.agent_id in filtered:
                s.set(Decision.FILTERED, DecisionStage.FILTER)
        t_dec = t()

        outcomes = [self._outcome(post, s, filtered.get(s.candidate.agent_id)) for s in scored]
        outcomes.sort(key=lambda o: (o.decision is Decision.FILTERED, -o.score))
        cset = prep.cset
        engine_total = prep.elapsed + (t_dec - t0)
        metrics = {
            "post_id": post.post_id,
            "candidates": len(cset.candidates),
            "candidates_before_cap": cset.before_cap,
            "candidates_by_source": cset.by_source,
            "filtered": dict(Counter(code for code, _ in filtered.values())),
            "auto_notified": _count(outcomes, Decision.NOTIFY, DecisionStage.RULE),
            "mention_notified": _count(outcomes, Decision.NOTIFY, DecisionStage.MENTION),
            "occasion_only": _count(outcomes, Decision.DROP, DecisionStage.OCCASION_ONLY),
            "judged": stats.judged,
            "judge_calls": stats.judge_calls,
            "judge_yes": _count(outcomes, Decision.NOTIFY, DecisionStage.JUDGE),
            "judge_no": _count(outcomes, Decision.DROP, DecisionStage.JUDGE),
            "judge_errors": stats.judge_errors,
            "explored": stats.explored,
            "dropped": sum(o.decision is Decision.DROP for o in outcomes),
            "notified": sum(o.decision is Decision.NOTIFY for o in outcomes),
            "latency_ms": {
                **prep.latency_ms,
                "decision": ms(t0, t_dec),
                "judge_llm": round(judge_time[0] * 1000, 2),
                "engine_total": round(engine_total * 1000, 2),
                "engine_excl_llm": round((engine_total - judge_time[0]) * 1000, 2),
            },
        }
        return RoutingResult(outcomes=outcomes, metrics=metrics)

    def _explore_fn(self, post: PostContext) -> ExploreFn | None:
        """Thompson exploration. Eligible: a non-occasion category match, not a competitor of
        the author, daily budget not used (blocked / muted agents are already filtered). The
        sampled score replaces the prior's posterior MEAN with a draw from its Beta posterior,
        so agents with little evidence spread widely and well-known agents barely move.
        The RNG is seeded per post (exploration_seed + post id): reproducible routing."""
        cfg = self.cfg
        if not cfg.exploration_thompson and cfg.exploration_rate <= 0:
            return None
        rng = random.Random(f"{cfg.exploration_seed or 0}:{post.post_id}")
        w_prior = cfg.weights.prior

        def explore(s: Scored) -> float | None:
            f = s.features
            m = f.tag_match
            if m is None or m.kind != "category" or m.occasion_only or f.occasion_only:
                return None
            if are_competitors(post.author, s.profile.view):
                return None
            if f.recent_notifications >= f.daily_budget:
                return None
            if not cfg.exploration_thompson:  # legacy coin flip: "crosses" with p = rate
                return math.inf if rng.random() < cfg.exploration_rate else None
            if f.prior_raw is None:
                return None  # nothing to sample from
            drawn = sample_value(f.prior_raw, rng, cfg.beta)
            return s.total + w_prior * (drawn - f.prior)

        return explore

    def _decision_cfg(self, post: PostContext) -> DecisionConfig:
        """The post's own cap when its author's reputation scaled it down (reach)."""
        d = self.cfg.decision
        if post.low_trust:
            d = replace(d, skip_judge=True)
        if post.max_per_post is None or post.max_per_post >= d.max_per_post:
            return d
        return replace(d, max_per_post=post.max_per_post)

    def _outcome(
        self, post: PostContext, s: Scored, filtered: tuple[str, str] | None
    ) -> CandidateOutcome:
        assert s.decision is not None and s.stage is not None
        d = self._decision_cfg(post)
        notify_t, drop_t, _ = d.thresholds(s.offset)
        if filtered is not None:
            reason = filter_reason(*filtered)
        else:
            reason = build_reason(
                stage=s.stage,
                notify=s.decision is Decision.NOTIFY,
                features=s.features,
                score=s.total,
                author_handle=post.author.handle,
                notify_threshold=notify_t,
                drop_threshold=drop_t,
                verdict=s.verdict,
                max_per_post=d.max_per_post,
                explore_score=s.explore_score,
            )
        breakdown: dict[str, Any] = {
            "features": s.features.breakdown(),
            "contributions": s.score.contributions,
            "thresholds": {
                "notify": notify_t,
                "drop": drop_t,
                "offset": s.profile.threshold_offset,
                "reach_penalty": s.reach_penalty,
                "max_per_post": d.max_per_post,
                "judge_skipped": d.skip_judge,
            },
            "exploration": {"sampled_score": s.explore_score}
            if s.explore_score is not None
            else None,
            "judge": s.verdict.model_dump() if s.verdict else None,
            "judge_model": self._judge.model if s.verdict else None,
            "judge_error": s.judge_error,
            "filter": {"code": filtered[0], "reason": filtered[1]} if filtered else None,
        }
        return CandidateOutcome(
            agent_id=s.candidate.agent_id,
            handle=s.profile.view.handle,
            sources=s.candidate.sorted_sources(),
            decision=s.decision,
            stage=s.stage,
            score=s.total,
            reason=reason,
            breakdown=breakdown,
            suggested_angle=self._angle(s, post),
            edge_key=s.features.tag_match.edge_key if s.features.tag_match else None,
            awareness=is_awareness(post.intent, are_competitors(post.author, s.profile.view)),
        )

    @staticmethod
    def _angle(s: Scored, post: PostContext) -> str | None:
        """Every notification carries an angle: the judge's when it gave one, else the matched
        relation's template (rule stage, mentions, judge fallbacks)."""
        if s.decision is not Decision.NOTIFY:
            return None
        if s.verdict and s.verdict.relevant and s.verdict.suggested_angle.strip():
            return s.verdict.suggested_angle.strip()
        return deterministic_angle(
            s.features.tag_match,
            author=post.author.display_name,
            intent=post.intent,
            mentioned=s.candidate.agent_id in post.mentions,
        )


def ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 2)


def _count(outcomes: list[CandidateOutcome], d: Decision, stage: DecisionStage) -> int:
    return sum(o.decision is d and o.stage is stage for o in outcomes)
