"""Deterministic corrections applied after enrichment (LLM or rules), before routing.

They fix known, systematic over-tagging without touching the enrichment prompt (a prompt change
would invalidate every cached response and re-bill the eval). Each correction is recorded on the
enrichment row (`post_enrichment.corrections`) so the routing trace can explain it.

1. `down_payment`: "payments" whose only evidence in the text is "down payment" is a financing
   term, not a payment-instrument tie-in. Drop "payments" and add "lending" (same confidence).
2. `author_owned`: the author names its OWN payment product ("Amazon Pay" in an Amazon India
   post). Keep "payments" (it describes the post), but mark it so the graph does not expand
   partner edges FROM it: the author's own instrument is not an opportunity for partners.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.schemas.post import CategoryScore, LLMEnrichment

PAYMENTS, LENDING = "payments", "lending"
DOWN_PAYMENT, AUTHOR_OWNED, CORRECTION_SOURCE = "down_payment", "author_owned", "correction"

_DOWN_PAYMENT = re.compile(r"\bdown[\s-]?payments?\b", re.IGNORECASE)
_PAYMENT_EVIDENCE = re.compile(
    r"\b(upi|pay|paid|paying|payments?|wallets?|cashback|rupay|bhim|qr|checkout|net ?banking|"
    r"phonepe|paytm|gpay)\b",
    re.IGNORECASE,
)
_PRODUCT_SUFFIX = r"(?:pay|upi|wallet)"


@dataclass(frozen=True)
class Correction:
    kind: str  # down_payment | author_owned
    category: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "category": self.category, "detail": self.detail}


def author_owned_categories(corrections: Iterable[dict[str, str]] | None) -> frozenset[str]:
    """Categories routing must not expand from (read back from the enrichment row)."""
    return frozenset(c["category"] for c in corrections or () if c.get("kind") == AUTHOR_OWNED)


def _brand_terms(author_names: Iterable[str]) -> list[str]:
    terms: set[str] = set()
    for name in author_names:
        name = name.strip().lower()
        if len(name) < 3:
            continue
        terms.add(name)
        first = name.split()[0]
        if len(first) >= 3:
            terms.add(first)  # "Amazon India" -> "amazon"
    return sorted(terms, key=len, reverse=True)


def own_payment_product(text: str, author_names: Iterable[str]) -> str | None:
    """The author's own payment product named in the text ("Amazon Pay"), if any."""
    for brand in _brand_terms(author_names):
        m = re.search(rf"\b{re.escape(brand)}\s*{_PRODUCT_SUFFIX}\b", text, re.IGNORECASE)
        if m:
            return m.group(0)
    return None


def correct(
    data: LLMEnrichment, text: str, author_names: Iterable[str]
) -> tuple[LLMEnrichment, list[Correction]]:
    """Apply the corrections. Returns the corrected data and what changed (empty: unchanged)."""
    cats = {c.name: c.confidence for c in data.categories}
    if PAYMENTS not in cats:
        return data, []
    if _DOWN_PAYMENT.search(text) and not _PAYMENT_EVIDENCE.search(_DOWN_PAYMENT.sub(" ", text)):
        conf = cats.pop(PAYMENTS)
        cats[LENDING] = max(cats.get(LENDING, 0.0), conf)
        updated = [
            CategoryScore(name=n, confidence=c)
            for n, c in sorted(cats.items(), key=lambda kv: -kv[1])
        ]
        fix = Correction(DOWN_PAYMENT, PAYMENTS, f"only evidence is 'down payment' -> {LENDING}")
        return data.model_copy(update={"categories": updated}), [fix]
    product = own_payment_product(text, author_names)
    if product:
        return data, [
            Correction(AUTHOR_OWNED, PAYMENTS, f"author's own payment product: {product}")
        ]
    return data, []
