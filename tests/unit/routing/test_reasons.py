from __future__ import annotations

from app.enums import DecisionStage
from app.routing.features import TagMatch
from app.routing.judge import JudgeVerdict
from app.routing.reasons import build_reason, filter_reason, match_lead
from tests.unit.routing.test_scoring import feats

DERIVED = TagMatch(
    "category", "payments", 0.6, 1.0, derived=True, relation="payment_partner",
    via="food_delivery", explanation="Payment-partner opportunity: food_delivery offer -> payments",
)  # fmt: skip


def reason(stage: DecisionStage, notify: bool, **kw: object) -> str:
    f = feats(tags=0.6, cosine=0.46, semantic=0.775)
    f = type(f)(**{**f.__dict__, "tag_match": DERIVED, "best_interest": "UPI cashback partnerships",
                   **kw})  # fmt: skip
    return build_reason(
        stage=stage, notify=notify, features=f, score=0.52, author_handle="swiggy",
        notify_threshold=0.45, drop_threshold=0.15,
        verdict=JudgeVerdict(relevant=notify, confidence=0.8, reason="stack UPI cashback"),
        max_per_post=25,
    )  # fmt: skip


def test_the_documented_example() -> None:
    assert reason(DecisionStage.RULE, True) == (
        "Payment-partner opportunity: food_delivery offer -> payments. "
        "Closest interest: 'UPI cashback partnerships' (sim 0.46)."
    )


def test_stage_specific_texts() -> None:
    assert reason(DecisionStage.JUDGE, True).endswith("Judge: relevant - stack UPI cashback")
    assert reason(DecisionStage.JUDGE, False).endswith("Judge: not relevant - stack UPI cashback")
    assert reason(DecisionStage.RULE, False).startswith(
        "Dropped: score 0.52 <= drop threshold 0.15"
    )
    assert "@mentioned by @swiggy" in reason(DecisionStage.MENTION, True)
    assert "budget used (31/30)" in reason(DecisionStage.BUDGET, False, recent_notifications=31)
    assert "cap of 25" in reason(DecisionStage.POST_CAP, False)
    assert "judge cap reached; score 0.52 >= midpoint" in reason(DecisionStage.JUDGE_CAP, True)


def test_leads_for_each_match_kind() -> None:
    assert "followed category food_delivery" in match_lead(
        TagMatch("category", "food_delivery", 0.75, 1.0), "swiggy"
    )
    assert match_lead(TagMatch("named", "PhonePe", 0.9, 1.0), "x") == "Names your company (PhonePe)"
    assert match_lead(None, "x").startswith("Semantic match only")
    assert filter_reason("self", "author's own agent") == "Filtered (self): author's own agent"


def test_occasion_only_drop_says_why_not_a_threshold() -> None:
    from app.enums import DecisionStage
    from app.routing.reasons import build_reason
    from tests.unit.routing.test_scoring import feats

    text = build_reason(stage=DecisionStage.OCCASION_ONLY, notify=False, features=feats(),
                        score=0.44, author_handle="jio", notify_threshold=0.45,
                        drop_threshold=0.15)  # fmt: skip
    assert "only match is through an occasion" in text
    assert "drop threshold" not in text  # 0.44 is not <= 0.15: the old text was wrong
