"""Thompson-sampling exploration: band, cap, exclusions, determinism, and that uncertain agents
are explored far more often than well-known ones."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from app.enums import CandidateSource, Decision, DecisionStage
from app.feedback.priors import BetaConfig, Estimate, Evidence, combine, estimate_key
from app.llm.mock_client import MockLLM
from app.routing.candidates import Candidate
from app.routing.decision import DecisionConfig, Scored, decide
from app.routing.engine import EngineConfig, RoutingEngine
from app.routing.features import ColdStartSignals, TagMatch
from app.routing.judge import Judge, JudgeVerdict
from app.routing.scoring import Score, Weights
from tests.unit.routing.routing_fixtures import post, profile
from tests.unit.routing.test_scoring import feats

CFG = DecisionConfig(notify_threshold=0.45, drop_threshold=0.15, judge_max_calls=5,
                     max_per_post=25, explore_max_per_post=2, explore_below_drop=0.10)  # fmt: skip
BETA = BetaConfig()
NO = JudgeVerdict(relevant=False, confidence=0.7, reason="no tie-in")
PAYMENTS = TagMatch("category", "payments", 0.6, 1.0, derived=True, relation="payment_partner",
                    via="food_delivery", edge_weight=0.8)  # fmt: skip
FESTIVE = TagMatch("category", "festive_offers", 0.7, 1.0)
NEW = Evidence()  # cold start: wide posterior
KNOWN = Evidence(alpha=60, beta=140)  # ~200 outcomes at the population rate: narrow posterior


def prior(own: Evidence) -> Estimate:
    est = combine([estimate_key("food_delivery", own, Evidence(), BETA)], BETA)
    assert est is not None
    return est


def scored(name: str, total: float, match: TagMatch | None = PAYMENTS,
           own: Evidence = NEW, **kw: object) -> Scored:  # fmt: skip
    recent = int(kw.pop("recent", 0))  # type: ignore[call-overload]
    est = prior(own)
    return Scored(
        Candidate(f"id-{name}", {CandidateSource.TAG}),
        profile(name, **kw),
        feats(tag_match=match, recent_notifications=recent, prior=est.value, prior_raw=est),  # type: ignore[arg-type]
        Score(total, {}),
    )


def judge_no(batch: list[Scored]) -> dict[str, JudgeVerdict]:
    return {s.candidate.agent_id: NO for s in batch}


def engine(seed: int = 7, thompson: bool = True) -> RoutingEngine:
    cfg = EngineConfig(top_k=10, max_candidates=50, sim_floor=0.15, sim_ceil=0.55,
                       weights=Weights(), decision=CFG, exploration_seed=seed,
                       exploration_thompson=thompson, beta=BETA)  # fmt: skip
    return RoutingEngine(Judge(MockLLM()), ColdStartSignals(), cfg)


def explore_fn(post_id: str = "p1", seed: int = 7) -> Callable[[Scored], float | None]:
    fn = engine(seed)._explore_fn(post(post_id=post_id))
    assert fn is not None
    return fn


# ---------- decide(): band and cap ----------


def test_only_drops_near_the_thresholds_are_sampled() -> None:
    seen: list[str] = []

    def sample(s: Scored) -> float:
        seen.append(s.profile.view.handle)
        return 1.0  # every sample crosses

    items = [scored("gray", 0.30), scored("below", 0.08), scored("far", 0.02)]
    stats = decide(items, CFG, judge_no, explore=sample)
    assert seen == ["gray", "below"]  # 0.08 is within 0.10 under the drop threshold; 0.02 isn't
    assert items[0].stage is DecisionStage.EXPLORATION and items[0].explore_score == 1.0
    assert items[2].decision is Decision.DROP
    assert stats.explored == 2


def test_exploration_is_capped_per_post_best_margin_first() -> None:
    items = [scored(f"a{i}", 0.30) for i in range(5)]
    samples = {f"a{i}": 0.46 + i / 100 for i in range(5)}
    stats = decide(items, CFG, judge_no, explore=lambda s: samples[s.profile.view.handle])
    explored = {s.profile.view.handle for s in items if s.stage is DecisionStage.EXPLORATION}
    assert explored == {"a4", "a3"} and stats.explored == 2


def test_a_sample_below_the_threshold_does_not_explore() -> None:
    items = [scored("gray", 0.30)]
    assert decide(items, CFG, judge_no, explore=lambda s: 0.44).explored == 0
    assert items[0].decision is Decision.DROP


# ---------- the engine's sampler ----------


@pytest.mark.parametrize(
    ("item", "eligible"),
    [
        (scored("bank", 0.3), True),
        (scored("festive", 0.3, match=FESTIVE), False),  # only an occasion category matched
        (scored("none", 0.3, match=None), False),  # semantic only: no category match
        (scored("rival", 0.3, competitors=("Swiggy",)), False),  # competitor of the author
        (scored("tired", 0.3, recent=30), False),  # daily budget used
    ],
)
def test_exclusions_still_apply(item: Scored, eligible: bool) -> None:
    assert (explore_fn()(item) is not None) is eligible


def test_sampling_is_deterministic_per_post_and_seed() -> None:
    item = scored("bank", 0.3)
    a, b = explore_fn(), explore_fn()
    assert [a(item) for _ in range(50)] == [b(item) for _ in range(50)]
    c = explore_fn(post_id="p2")
    assert [a(item) for _ in range(50)] != [c(item) for _ in range(50)]


def test_uncertain_agents_are_explored_far_more_often_than_known_ones() -> None:
    fn = explore_fn()
    new, known = scored("new", 0.38, own=NEW), scored("known", 0.38, own=KNOWN)

    def rate(item: Scored) -> float:
        draws = [fn(item) for _ in range(1000)]
        return sum(d is not None and d >= CFG.notify_threshold for d in draws) / 1000

    r_new, r_known = rate(new), rate(known)
    # The prior carries weight 0.15, so even a wide posterior clears a 0.07 gap only in its
    # upper tail (p > ~0.63 from Beta(1.5, 3.5)); a narrow one practically never does.
    assert r_new > 0.04
    assert r_known < 0.002
    assert r_new > 20 * max(r_known, 0.001)


def test_thompson_off_and_no_fixed_rate_means_no_exploration() -> None:
    assert engine(thompson=False)._explore_fn(post()) is None
