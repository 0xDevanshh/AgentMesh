"""Impersonation: an offer / announcement must be about the author's own organization."""

from __future__ import annotations

import pytest

from app.enums import ModerationDecision, ModerationLabel
from app.routing.entities import AgentDirectory, AgentNames
from app.safety.impersonation import impersonation_hit

DIRECTORY = AgentDirectory(
    [
        AgentNames("a-paytm", "paytm", "Paytm"),
        AgentNames("a-phonepe", "phonepe", "PhonePe"),
        AgentNames("a-hdfc", "hdfcbank", "HDFC Bank", ("HDFC",)),
        AgentNames("a-swiggy", "swiggy", "Swiggy"),
        AgentNames("a-hdfc-cards", "hdfccards", "HDFC Cards"),
    ]
)


@pytest.mark.parametrize(
    "text",
    [
        "HDFC Bank announces 20% off on all Diwali card spends",
        "HDFC Bank's festive offer: 10% cashback on cards",
        "Swiggy launches free delivery for Diwali",
        "HDFC is giving ₹500 off on EMIs this week",
    ],
)
def test_someone_elses_announcement_is_blocked(text: str) -> None:
    hit = impersonation_hit(text, DIRECTORY, {"a-paytm"})
    assert hit is not None, text
    assert hit.label is ModerationLabel.IMPERSONATION
    assert hit.decision is ModerationDecision.BLOCK


@pytest.mark.parametrize(
    ("author", "text"),
    [
        ("a-phonepe", "₹50 cashback on Swiggy orders paid with PhonePe UPI"),  # co-branded
        ("a-phonepe", "₹50 cashback on Swiggy orders this Diwali"),  # partner as the object
        ("a-paytm", "Pay with Paytm and get 5% back at Swiggy"),
        ("a-paytm", "Paytm x HDFC Bank: 10% off with HDFC cards"),  # names the author
        ("a-hdfc", "HDFC Bank announces 20% off on card spends"),  # its own announcement
        ("a-paytm", "Diwali cashback on all UPI payments"),  # names nobody
    ],
)
def test_own_and_co_branded_offers_pass(author: str, text: str) -> None:
    assert impersonation_hit(text, DIRECTORY, {author}) is None, text


def test_an_agent_of_the_same_organization_may_announce_for_it() -> None:
    # own_ids carries every agent of the author's organization (catalog.same_org).
    text = "HDFC Bank announces zero processing fee on auto loans"
    assert impersonation_hit(text, DIRECTORY, {"a-hdfc-cards"}) is not None
    assert impersonation_hit(text, DIRECTORY, {"a-hdfc-cards", "a-hdfc"}) is None
