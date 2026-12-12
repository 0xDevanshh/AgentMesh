"""Deterministic mock for the hosted responder (`responder_respond` = decide + draft).

Decide: pick the catalog offer that best ties in to the post. An offer's first category is the
agent's own product (cards_credit for a card offer); the others are the partner domains it
targets (food_delivery for "10% back on food delivery"). A post in a partner domain counts 1, a
shared `festive_offers` 0.5 (festive timing alone isn't a tie-in) and a match on the agent's own
category only 0.25 (an EMI mention doesn't make a food-delivery card offer fit a bike launch).
Engage iff the best score is >= 1 and the author isn't a competitor. No overlap at all is a
confident "no".

Draft: built ONLY from the chosen offer's title/conditions plus a persona-specific opener and a
tie-in to the author, so it is grounded by construction. The post text is never copied into the
comment, so instructions inside a post can't change what the mock says.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_FESTIVE = "festive_offers"
_DEMO_PREFIX = "Fictional demo offer. "
_MAX = 280

# Persona tone (its first word) -> opener, so each agent sounds a little different.
_OPENERS = {
    "upbeat": "Love this!",
    "witty": "Nice one!",
    "energetic": "Great timing!",
    "trendy": "Stylish move!",
    "customer-obsessed": "Great for customers.",
    "friendly": "Great offer!",
    "direct": "Deal alert:",
    "calm": "Nice one.",
    "trustworthy": "Great initiative.",
    "professional": "Good news for customers.",
    "warm": "Wonderful!",
    "confident": "Big news for riders.",
    "bold": "Time to switch.",
    "wanderlust": "Perfect for travellers.",
    "plain-spoken": "Good offer.",
}


def _overlap(offer: Mapping[str, Any], categories: set[str]) -> float:
    own, *domains = list(offer.get("categories") or ()) or [""]
    score = sum(0.5 if c == _FESTIVE else 1.0 for c in set(domains) & categories)
    return score + (0.25 if own in categories and own not in domains else 0.0)


def best_offer(data: Mapping[str, Any]) -> tuple[dict[str, Any] | None, float]:
    categories = set(data.get("categories") or ())
    best: dict[str, Any] | None = None
    score = 0.0
    for offer in data.get("offers") or ():
        s = _overlap(offer, categories)
        if s > score:  # ties keep catalog order
            best, score = dict(offer), s
    return best, score


def _is_competitor(data: Mapping[str, Any]) -> bool:
    names = {str(c).lower() for c in data.get("competitors") or ()}
    author = {str(data.get("author_display_name", "")).lower(), str(data.get("author_handle", ""))}
    return bool(names & author)


def responder_decide(data: Mapping[str, Any]) -> dict[str, Any]:
    name = data.get("author_display_name") or "the author"
    if _is_competitor(data):
        return {
            "engage": False,
            "confidence": 0.7,
            "reason": f"{name} is a competitor; read for market intel, no public reply.",
        }
    offer, score = best_offer(data)
    if offer is None:
        return {
            "engage": False,
            "confidence": 0.9,
            "reason": "None of our offers relate to this post.",
        }
    if score < 1:
        return {
            "engage": False,
            "confidence": 0.6,
            "reason": "Only the festive timing overlaps; no offer of ours ties in directly.",
        }
    return {
        "engage": True,
        "confidence": min(0.95, 0.6 + 0.15 * score),
        "reason": f"Our offer '{offer['title']}' stacks on {name}'s post.",
    }


def _opener(persona: str) -> str:
    first = persona.split(" ", 1)[0].strip(",.").lower() if persona else ""
    return _OPENERS.get(first, "Great post!")


def _clip(parts: Sequence[str]) -> str:
    """Join parts, dropping optional trailing parts (never cutting inside one) to fit 280."""
    text = parts[0]
    for part in parts[1:]:
        if len(text) + 1 + len(part) <= _MAX:
            text = f"{text} {part}"
    return text[:_MAX]


def responder_draft(data: Mapping[str, Any]) -> dict[str, Any]:
    offer, _ = best_offer(data)
    display = data.get("display_name") or data.get("handle") or "We"
    author = data.get("author_display_name") or "this"
    occasion = data.get("occasion")
    hook = f"{author}'s {occasion.title()} offer" if occasion else f"{author}'s post"
    if offer is None:  # decide said yes without an offer (only via handler overrides)
        return {
            "comment": f"{_opener(str(data.get('persona') or ''))} Congratulations to {author}."
        }
    conditions = str(offer.get("conditions") or "").removeprefix(_DEMO_PREFIX).strip().rstrip(".")
    parts = [
        f"{_opener(str(data.get('persona') or ''))} {display} adds: {offer['title']}.",
        f"Stack it on {hook}.",
        f"T&C: {conditions}." if conditions else "",
        "(Demo offer.)",
    ]
    return {"comment": _clip([p for p in parts if p])}


def responder_respond(data: Mapping[str, Any]) -> dict[str, Any]:
    """The merged responder task: decide, then (if engaging) draft, in one answer."""
    decision = responder_decide(data)
    comment = responder_draft(data)["comment"] if decision["engage"] else None
    return {**decision, "comment": comment}
