"""Exploration: which drops may be explored, and at what rate (seeded RNG)."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from app.enums import CandidateSource, Decision, DecisionStage
from app.llm.mock_client import MockLLM
from app.routing.candidates import Candidate
from app.routing.decision import DecisionConfig, Scored, decide
from app.routing.engine import EngineConfig, RoutingEngine
from app.routing.features import ColdStartSignals, TagMatch
from app.routing.judge import Judge, JudgeVerdict
from app.routing.scoring import Score, Weights
from tests.unit.routing.routing_fixtures import post, profile
from tests.unit.routing.test_scoring import feats

CFG = DecisionConfig(notify_threshold=0.45, drop_threshold=0.15, judge_max_calls=5, max_per_post=5)
NO = JudgeVerdict(relevant=False, confidence=0.7, reason="no tie-in")
PAYMENTS = TagMatch("category", "payments", 0.6, 1.0, derived=True, relation="payment_partner",
                    via="food_delivery", edge_weight=0.8)  # fmt: skip
FESTIVE = TagMatch("category", "festive_offers", 0.7, 1.0)


def scored(name: str, total: float, match: TagMatch | None = PAYMENTS, **kw: object) -> Scored:
    recent = int(kw.pop("recent", 0))  # type: ignore[call-overload]
    return Scored(
        Candidate(f"id-{name}", {CandidateSource.TAG}),
        profile(name, **kw),
        feats(tag_match=match, recent_notifications=recent),  # type: ignore[arg-type]
        Score(total, {}),
    )


def judge_no(batch: list[Scored]) -> dict[str, JudgeVerdict]:
    return {s.candidate.agent_id: NO for s in batch}


def engine(rate: float, seed: int = 7) -> RoutingEngine:
    cfg = EngineConfig(top_k=10, max_candidates=50, sim_floor=0.15, sim_ceil=0.55,
                       weights=Weights(), decision=CFG, exploration_rate=rate,
                       exploration_seed=seed)  # fmt: skip
    return RoutingEngine(Judge(MockLLM()), ColdStartSignals(), cfg)


def explore_fn(rate: float = 1.0) -> Callable[[Scored], bool]:
    fn = engine(rate)._explore_fn(post())
    assert fn is not None
    return fn


def test_judge_drops_in_the_band_are_explored() -> None:
    items = [scored("mid", 0.30), scored("low", 0.10)]
    stats = decide(items, CFG, judge_no, explore=lambda s: True)
    assert items[0].stage is DecisionStage.EXPLORATION and items[0].decision is Decision.NOTIFY
    assert items[1].stage is DecisionStage.RULE and items[1].decision is Decision.DROP
    assert stats.explored == 1


def test_no_exploration_when_disabled() -> None:
    assert engine(0.0)._explore_fn(post()) is None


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
def test_exploration_eligibility(item: Scored, eligible: bool) -> None:
    assert explore_fn()(item) is eligible


def test_exploration_rate_is_close_to_the_setting_and_reproducible() -> None:
    item = scored("bank", 0.3)
    a, b = explore_fn(0.02), explore_fn(0.02)
    hits_a = [a(item) for _ in range(20_000)]
    hits_b = [b(item) for _ in range(20_000)]
    assert hits_a == hits_b  # same seed, same draws
    assert sum(hits_a) / len(hits_a) == pytest.approx(0.02, abs=0.004)
