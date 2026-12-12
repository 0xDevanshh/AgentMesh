"""Grounding rule: a drafted comment may only quote amounts and percentages from the catalog.

Every ₹ amount (₹50, Rs. 1,500, INR 200, ₹2 lakh) and every percentage (10%, 9.5 percent) in the
comment must also appear somewhere in the agent's offer catalog (titles or conditions). Values
are normalized first ("₹1,500" == "Rs 1500"), so formatting differences don't matter but a
different number does. This is what stops an LLM (or a prompt-injected post) from promising
"₹10,000 cashback" that the business never offered.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from app.responder.schemas import Offer

_RUPEE = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lakhs|crore|crores|cr)?\b",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|per\s?cent\b)", re.IGNORECASE)
_SUFFIX = {"lakhs": "lakh", "crores": "crore", "cr": "crore"}


def _number(raw: str) -> str:
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value.lstrip("0") or "0"


def figures(text: str) -> set[str]:
    """Normalized money and percentage figures: {"₹50", "₹2lakh", "10%"}."""
    out = set()
    for m in _RUPEE.finditer(text):
        suffix = (m.group(2) or "").lower()
        out.add(f"₹{_number(m.group(1))}{_SUFFIX.get(suffix, suffix)}")
    for m in _PERCENT.finditer(text):
        out.add(f"{_number(m.group(1))}%")
    return out


def catalog_figures(offers: Iterable[Offer]) -> set[str]:
    found: set[str] = set()
    for o in offers:
        found |= figures(f"{o.title}. {o.conditions}")
    return found


def ungrounded(text: str, offers: Iterable[Offer]) -> list[str]:
    """Figures in `text` that the catalog doesn't contain (empty = grounded)."""
    return sorted(figures(text) - catalog_figures(offers))
