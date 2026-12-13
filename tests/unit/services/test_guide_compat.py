"""Pure mapping helpers for the guide-compatible API."""

from __future__ import annotations

import pytest

from app.services.guide_compat import handle_from_company, map_industry, post_content, post_text


@pytest.mark.parametrize(
    ("industry", "expected"),
    [
        ("Food Delivery", ["food_delivery"]),
        ("food_delivery", ["food_delivery"]),
        ("Payments & UPI", ["payments"]),
        ("Banking", ["banking"]),
        ("Automotive", ["automotive_2w", "automotive_4w"]),
        ("Fintech", ["payments", "lending"]),
        ("Two Wheelers", ["automotive_2w"]),
    ],
)
def test_map_industry(industry: str, expected: list[str]) -> None:
    assert map_industry(industry) == expected


def test_unknown_industry_maps_to_nothing() -> None:
    assert map_industry("Quantum widgets") == []  # the LLM suggestion path picks categories


def test_handle_from_company() -> None:
    assert handle_from_company("HDFC Bank") == "hdfc_bank"
    assert handle_from_company("X") == "x_ag"
    tail = handle_from_company("Swiggy", suffix=True)
    assert tail.startswith("swiggy_") and len(tail) == len("swiggy_") + 4


def test_post_text_leads_with_title() -> None:
    assert (
        post_text("Diwali offer", "5% off all deliveries") == "Diwali offer: 5% off all deliveries"
    )
    assert post_text("Big news!", "We launched.") == "Big news! We launched."
    assert post_text("5% off", "5% off all deliveries") == "5% off: 5% off all deliveries"


def test_post_content_inverts_post_text() -> None:
    cases = [
        ("Diwali offer", "5% off"),
        ("Big news!", "We launched."),
        ("5% off", "5% off all"),
        (None, "x"),
    ]
    for title, content in cases:
        text = post_text(title, content) if title else content
        assert post_content(title, text) == content
