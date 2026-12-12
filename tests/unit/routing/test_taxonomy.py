from __future__ import annotations

from app.routing.taxonomy import (
    CATEGORIES,
    CATEGORY_IDS,
    keep_valid_categories,
    match_categories,
    taxonomy_prompt_block,
)


def test_taxonomy_shape() -> None:
    assert 20 <= len(CATEGORIES) <= 25
    assert len(CATEGORY_IDS) == len(CATEGORIES)  # unique ids
    assert all(c.description and c.keywords for c in CATEGORIES)


def test_keep_valid_categories_drops_unknown_and_dedupes() -> None:
    assert keep_valid_categories(["Payments", "crypto", "payments", "banking"]) == [
        "payments",
        "banking",
    ]
    assert keep_valid_categories(["payments", "banking", "lending"], limit=2) == [
        "payments",
        "banking",
    ]


def test_match_categories() -> None:
    assert match_categories("UPI payments and cashback wallet")[0] == "payments"
    assert "automotive_2w" in match_categories("Motorcycles and scooters, two-wheeler loans")
    assert match_categories("nothing relevant here at all") == []


def test_match_categories_is_whole_word() -> None:
    # Regression: "car" used to match inside "card", tagging PhonePe as automotive_4w.
    cats = match_categories("We offer wallet and card payments with cashback.")
    assert "automotive_4w" not in cats
    assert cats[:2] == ["payments", "cards_credit"]
    assert match_categories("New SUV and car launch") == ["automotive_4w"]


def test_prompt_block_lists_every_category() -> None:
    block = taxonomy_prompt_block()
    assert all(f"- {c.id}:" in block for c in CATEGORIES)
