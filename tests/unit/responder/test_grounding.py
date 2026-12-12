"""Grounding: ₹ amounts and percentages in a comment must come from the offer catalog."""

from __future__ import annotations

from app.responder.grounding import catalog_figures, figures, ungrounded
from app.responder.schemas import Offer

CATALOG = (
    Offer("₹50 cashback on food delivery orders paid via PhonePe UPI",
          "Fictional demo offer. Festive season, min order ₹199"),
    Offer("10% instant discount up to ₹1,500", "Min cart ₹4,999"),
    Offer("Two-wheeler loans from 9.5% p.a.", "Tenure up to 36 months"),
)  # fmt: skip


def test_figures_are_normalized() -> None:
    assert figures("Get ₹1,500 off, or Rs. 1500, or INR 1500.00") == {"₹1500"}
    assert figures("10% off, 9.50 percent APR, ₹2 lakh cover") == {"10%", "9.5%", "₹2lakh"}
    assert figures("no numbers here; offers 5 days") == set()


def test_catalog_figures_include_titles_and_conditions() -> None:
    assert {"₹50", "₹199", "10%", "₹1500", "₹4999", "9.5%"} <= catalog_figures(CATALOG)


def test_grounded_comment_passes() -> None:
    text = "Pay with PhonePe UPI and get ₹50 cashback (min order ₹199). Cards: 10% up to Rs 1500."
    assert ungrounded(text, CATALOG) == []


def test_invented_amount_is_rejected() -> None:
    assert ungrounded("Extra ₹10,000 cashback for everyone!", CATALOG) == ["₹10000"]
    assert ungrounded("Now 12% off", CATALOG) == ["12%"]


def test_number_free_comment_is_grounded() -> None:
    assert ungrounded("Great offer, Swiggy! Pay with PhonePe UPI.", CATALOG) == []


def test_narrow_no_break_spaces_from_real_models_are_normalized() -> None:
    # gpt-oss writes "₹\u202f50" and "10\u202f%"; they must match the catalog's "₹50" / "10%".
    assert figures("Get ₹\u202f50 back and 10\u202f% off") == {"₹50", "10%"}
