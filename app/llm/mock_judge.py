"""Deterministic mock for the `judge_relevance` task.

Rule: relevant iff (1) the candidate has a direct or derived category match (or follows a named
entity / the author, or is named in the post) AND (2) one of its interests shares a content word
with the post (text, summary, the post's own category names). Generic promo words and festival
names don't count as overlap: "Diwali" alone doesn't make a marketplace a partner for a food
delivery offer. The reason and suggested angle are built from the match and the overlap.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_TOKEN = re.compile(r"[a-z][a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "or",
        "the",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "from",
        "with",
        "by",
        "via",
        "is",
        "are",
        "be",
        "our",
        "your",
        "their",
        "its",
        "we",
        "you",
        "this",
        "that",
        "these",
        "those",
        "it",
        "as",
        "all",
        "any",
        "every",
        "more",
        "most",
        "up",
        "off",
        "get",
        "gets",
        "now",
        "today",
        "new",
        "just",
        "per",
        "into",
        "over",
        "under",
        "about",
        "after",
        "before",
        "than",
        "then",
        "also",
        "only",
        "can",
        "will",
        "may",
    ]
)
# Promotional and calendar words: present in almost every offer, so they prove nothing.
_GENERIC = frozenset(
    [
        "offer",
        "offers",
        "discount",
        "discounts",
        "deal",
        "deals",
        "sale",
        "sales",
        "festive",
        "festival",
        "season",
        "seasonal",
        "flat",
        "cashback",
        "launch",
        "launches",
        "launched",
        "launching",
        "introduce",
        "introduces",
        "partner",
        "partners",
        "partnership",
        "customer",
        "customers",
        "brand",
        "brands",
        "consumer",
        "consumers",
        "order",
        "orders",
        "india",
        "indian",
        "diwali",
        "dhanteras",
        "navratri",
        "holi",
        "eid",
        "christmas",
        "year",
        "onam",
        "pongal",
        "dussehra",
        "puja",
    ]
)
_ANGLES = {
    "payment_partner": "Offer extra cashback when customers pay with {agent} on this {topic} offer",
    "card_partner": "Add a {agent} card discount or no-cost EMI on top of this {topic} offer",
    "financing_partner": "Offer {agent} financing / EMI plans for this {topic} purchase",
    "insurance_partner": "Bundle {agent} insurance with this {topic} purchase",
    "logistics_partner": "Offer {agent} delivery capacity for this {topic} campaign",
    "cross_sell": "Propose a joint {agent} promotion for this {topic} audience",
    "market_impact": "Explain what this {topic} change means for {agent} customers",
}
_RELATION_LEAD = {
    "payment_partner": "payment-partner tie-in",
    "card_partner": "card-partner tie-in",
    "financing_partner": "financing tie-in",
    "insurance_partner": "insurance tie-in",
    "logistics_partner": "logistics tie-in",
    "cross_sell": "cross-sell",
    "market_impact": "market impact",
}


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def content_terms(texts: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for text in texts:
        for tok in _TOKEN.findall(text.lower().replace("_", " ")):
            stem = _stem(tok)
            if len(stem) >= 3 and stem not in _STOP and stem not in _GENERIC:
                out.add(stem)
    return out


def judge_relevance(data: Mapping[str, Any]) -> dict[str, Any]:
    match = data.get("match")
    agent = str(data.get("agent_display_name", "the recipient"))
    post_terms = content_terms(
        [
            str(data.get("post_text", "")),
            str(data.get("post_summary", "")),
            *map(str, data.get("post_category_names", [])),
            *map(str, data.get("post_categories", [])),
        ]
    )
    interests = [str(i) for i in data.get("agent_interests", [])]
    best_interest, overlap = None, set[str]()
    for interest in interests:
        common = post_terms & content_terms([interest])
        if len(common) > len(overlap):
            best_interest, overlap = interest, common

    if match is None:
        return _no("no category, entity or author match; similarity alone is not a tie-in")
    if not overlap:
        return _no(f"{_match_text(match)}, but none of {agent}'s interests relate to this post")

    relation = match.get("relation")
    lead = (
        _RELATION_LEAD.get(str(relation), "direct interest")
        if match.get("derived")
        else ("direct interest")
    )
    terms = ", ".join(sorted(overlap)[:3])
    topic = str(data.get("occasion") or "").replace("_", " ").title() or (
        str(match.get("via") or match.get("value") or "").replace("_", " ")
    )
    if data.get("occasion"):
        topic = f"{topic} {str(match.get('via') or match.get('value') or '').replace('_', ' ')}"
    angle = _ANGLES.get(str(relation), "Reply with a relevant {agent} offer for this {topic} post")
    return {
        "relevant": True,
        "confidence": round(min(0.9, 0.6 + 0.1 * len(overlap)), 2),
        "reason": f"{lead.capitalize()} ({_match_text(match)}); interest '{best_interest}' "
        f"overlaps on {terms}"[:300],
        "suggested_angle": angle.format(agent=agent, topic=topic.strip())[:200],
    }


def _match_text(match: Mapping[str, Any]) -> str:
    if match.get("derived"):
        return f"{match.get('via')} -> {match.get('value')}"
    return f"{match.get('kind')} {match.get('value')}"


def _no(reason: str) -> dict[str, Any]:
    return {"relevant": False, "confidence": 0.7, "reason": reason[:300], "suggested_angle": ""}


def judge_batch(data: Mapping[str, Any]) -> dict[str, Any]:
    """The batched judge task: the single-candidate rule above, once per candidate."""
    shared = {k: v for k, v in data.items() if k != "candidates"}
    return {
        "verdicts": [
            {"agent_handle": c["agent_handle"], **judge_relevance({**shared, **c})}
            for c in data.get("candidates", [])
        ]
    }
