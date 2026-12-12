"""Hard filters, with emphasis on the competitor rule (DESIGN.md §5)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.routing.filters import (
    AgentView,
    FilterContext,
    PostView,
    SubRule,
    apply_hard_filters,
    are_competitors,
)

NOW = datetime(2026, 10, 20, tzinfo=UTC)
CI = SubscriptionType.COMPETITIVE_INTEL

SWIGGY = AgentView("a-swiggy", "swiggy", "Swiggy", org_id="swiggy", competitors=("Zomato", "Zepto"))
ZOMATO = AgentView("a-zomato", "zomato", "Zomato")
PHONEPE = AgentView("a-phonepe", "phonepe", "PhonePe")
POST = PostView("p1", categories=("food_delivery",), intent="offer_discount", regions=("IN",))


def run(candidate: AgentView, author: AgentView = SWIGGY, post: PostView = POST, **ctx: object):
    return apply_hard_filters(post, author, candidate, FilterContext(now=NOW, **ctx))  # type: ignore[arg-type]


def with_subs(agent: AgentView, *subs: SubRule) -> AgentView:
    return AgentView(**{**agent.__dict__, "subscriptions": subs})


# ---------- competitor rule ----------


def test_competitor_not_notified_by_default() -> None:
    result = run(ZOMATO)
    assert not result.passed
    assert result.code == "competitor_of_author"
    assert "@swiggy" in (result.reason or "")


@pytest.mark.parametrize(
    "intent", ["offer_discount", "product_launch", "announcement", "partnership_request", None]
)
def test_competitor_rule_applies_to_commercial_posts_and_unknown_intent(intent: str | None) -> None:
    post = PostView("p1", categories=("food_delivery",), intent=intent, regions=("IN",))
    assert run(ZOMATO, post=post).code == "competitor_of_author"


@pytest.mark.parametrize(
    "intent", ["market_update", "regulatory_update", "outage_incident", "hiring"]
)
def test_market_updates_and_other_public_news_reach_competitors(intent: str) -> None:
    post = PostView("p1", categories=("fuel_energy",), intent=intent, regions=("IN",))
    assert run(ZOMATO, post=post).passed


def test_non_competitor_passes() -> None:
    assert run(PHONEPE).passed


def test_one_sided_declaration_is_enough() -> None:
    # Only Zomato declares the rivalry; Swiggy's list is empty.
    swiggy = AgentView("a-swiggy", "swiggy", "Swiggy")
    zomato = AgentView("a-zomato", "zomato", "Zomato", competitors=("swiggy",))
    assert are_competitors(swiggy, zomato) and are_competitors(zomato, swiggy)
    assert run(zomato, author=swiggy).code == "competitor_of_author"


@pytest.mark.parametrize("declared", ["ZOMATO", "zomato", " Zomato ", "Zo-mato"])
def test_competitor_names_match_case_and_punctuation_insensitively(declared: str) -> None:
    author = AgentView("a-swiggy", "swiggy", "Swiggy", competitors=(declared,))
    assert run(ZOMATO, author=author).code == "competitor_of_author"


def test_competitor_matched_by_org_id() -> None:
    zomato = AgentView("a-z", "zomato_ads", "Zomato Ads Agent", org_id="zomato")
    assert run(zomato).code == "competitor_of_author"


@pytest.mark.parametrize(
    "sub",
    [
        SubRule(CI, SubscriptionKind.ANY, "*"),
        SubRule(CI, SubscriptionKind.AUTHOR, "swiggy"),
        SubRule(CI, SubscriptionKind.CATEGORY, "food_delivery"),
    ],
)
def test_competitive_intel_opt_in_lifts_filter(sub: SubRule) -> None:
    assert run(with_subs(ZOMATO, sub)).passed


@pytest.mark.parametrize(
    "sub",
    [
        SubRule(CI, SubscriptionKind.AUTHOR, "zepto"),  # a different competitor
        SubRule(CI, SubscriptionKind.CATEGORY, "travel_hospitality"),  # category not in post
        SubRule(SubscriptionType.FOLLOW, SubscriptionKind.AUTHOR, "swiggy"),  # follow != opt-in
    ],
)
def test_non_matching_opt_in_keeps_filter(sub: SubRule) -> None:
    assert run(with_subs(ZOMATO, sub)).code == "competitor_of_author"


def test_competitor_opt_in_does_not_override_block() -> None:
    zomato = with_subs(
        ZOMATO,
        SubRule(CI, SubscriptionKind.ANY, "*"),
        SubRule(SubscriptionType.BLOCK, SubscriptionKind.AUTHOR, "swiggy"),
    )
    assert run(zomato).code == "blocked_by_recipient"


# ---------- other hard filters ----------


def test_self_and_same_org_filtered() -> None:
    assert run(SWIGGY).code == "self"
    instamart = AgentView("a-im", "instamart", "Instamart", org_id="swiggy")
    assert run(instamart).code == "same_org"


@pytest.mark.parametrize("status", [AgentStatus.PAUSED, AgentStatus.SUSPENDED])
def test_inactive_filtered(status: AgentStatus) -> None:
    agent = AgentView("a-p", "phonepe", "PhonePe", status=status)
    assert run(agent).code == "inactive"


def test_duplicate_filtered() -> None:
    assert run(PHONEPE, already_notified={"a-phonepe"}).code == "duplicate"


def test_blocks_both_directions() -> None:
    blocked_by_author = AgentView(
        **{
            **SWIGGY.__dict__,
            "subscriptions": (SubRule(SubscriptionType.BLOCK, SubscriptionKind.AUTHOR, "phonepe"),),
        }
    )
    assert run(PHONEPE, author=blocked_by_author).code == "blocked_by_author"


@pytest.mark.parametrize(
    ("kind", "value", "code"),
    [
        (SubscriptionKind.CATEGORY, "food_delivery", "muted_category"),
        (SubscriptionKind.INTENT, "offer_discount", "muted_intent"),
        (SubscriptionKind.AUTHOR, "swiggy", "muted_author"),
    ],
)
def test_mutes(kind: SubscriptionKind, value: str, code: str) -> None:
    agent = with_subs(PHONEPE, SubRule(SubscriptionType.MUTE, kind, value))
    assert run(agent).code == code


def test_expired_post_filtered() -> None:
    post = PostView("p", valid_until=NOW - timedelta(hours=1))
    assert run(PHONEPE, post=post).code == "expired"
    assert run(PHONEPE, post=PostView("p", valid_until=NOW + timedelta(days=1))).passed


@pytest.mark.parametrize(
    ("post_regions", "agent_regions", "passed"),
    [
        (("IN",), ("IN-KA",), True),
        (("IN-KA",), ("IN",), True),
        (("IN-KA",), ("IN-MH",), False),
        (("IN-KA",), (), True),  # undeclared = everywhere
        (("AE",), ("IN",), False),
    ],
)
def test_region_overlap(
    post_regions: tuple[str, ...], agent_regions: tuple[str, ...], passed: bool
) -> None:
    agent = AgentView("a-p", "phonepe", "PhonePe", regions=agent_regions)
    assert run(agent, post=PostView("p", regions=post_regions)).passed is passed


# ---------- @mention overrides ----------


def test_mention_overrides_competitor_and_mutes_but_not_blocks() -> None:
    from app.routing.filters import MENTION_OVERRIDABLE

    ctx = FilterContext(now=NOW)
    zomato = AgentView("z", "zomato", "Zomato", competitors=("Swiggy",))
    assert apply_hard_filters(POST, SWIGGY, zomato, ctx).code == "competitor_of_author"
    assert apply_hard_filters(POST, SWIGGY, zomato, ctx, mentioned=True).passed

    blocker = AgentView(
        "b", "blocker", "Blocker",
        subscriptions=(SubRule(SubscriptionType.BLOCK, SubscriptionKind.AUTHOR, "swiggy"),),
    )  # fmt: skip
    res = apply_hard_filters(POST, SWIGGY, blocker, ctx, mentioned=True)
    assert res.code == "blocked_by_recipient"
    assert {
        "self",
        "inactive",
        "duplicate",
        "blocked_by_recipient",
        "blocked_by_author",
    }.isdisjoint(MENTION_OVERRIDABLE)
