"""Duplicate / flood helpers: normalization and the hash used for exact copies."""

from __future__ import annotations

from app.safety.dedupe import normalize, text_hash


def test_case_punctuation_and_spacing_do_not_make_a_post_different() -> None:
    a = "5% off ALL deliveries on Diwali!!"
    b = "  5% off all deliveries, on Diwali "
    assert normalize(a) == normalize(b) == "5% off all deliveries on diwali"
    assert text_hash(a) == text_hash(b)


def test_amounts_and_words_do() -> None:
    assert text_hash("₹50 cashback on Swiggy") != text_hash("₹500 cashback on Swiggy")
    assert text_hash("5% off deliveries") != text_hash("5% off groceries")
    assert len(text_hash("x")) == 64
