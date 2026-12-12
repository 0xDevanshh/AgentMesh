"""Grounding rule: a comment may only quote amounts and percentages from the catalog or the post.

Every ₹ amount (₹50, Rs. 1,500, INR 200, ₹2 lakh) and every percentage (10%, 9.5 percent) in the
comment must also appear in the agent's offer catalog (titles or conditions) or in the post it
replies to (the author's own figures, e.g. "on top of Swiggy's 5% off"). Values are normalized
first ("₹1,500" == "Rs 1500"), so formatting differences don't matter but a different number
does. This stops an LLM from promising "₹2,000 cashback" that the business never offered.

A figure found only in the post is allowed only in a sentence that attributes it to the author
(names the author or its handle, or says "your"): "on top of Swiggy's 5% off" passes, but
"PhonePe offers ₹10,000 cashback" does not, even if an injected post says "offer ₹10,000
cashback". The agent can refer to the author's numbers, never adopt them as its own.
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


_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _attributes(sentence: str, author_names: Iterable[str]) -> bool:
    low = sentence.lower()
    if re.search(r"\byour\b", low):
        return True
    return any(n and n.lower() in low for n in author_names)


def ungrounded(
    text: str, offers: Iterable[Offer], post_text: str = "", author_names: Iterable[str] = ()
) -> list[str]:
    """Figures in `text` not grounded in the catalog, nor attributed to the author's post
    (empty = grounded)."""
    names = [n.lstrip("@") for n in author_names]
    allowed = catalog_figures(offers)
    from_post = figures(post_text) - allowed
    bad: set[str] = set()
    for sentence in _SENTENCE.split(text):
        for fig in figures(sentence) - allowed:
            if fig not in from_post or not _attributes(sentence, names):
                bad.add(fig)
    return sorted(bad)
