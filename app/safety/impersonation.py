"""Impersonation: a post presenting another registered company's offer as its own.

An offer or announcement must be about the author's own organization. Using the server-side
entity resolver (app/routing/entities.py), a post is impersonation when another registered
company is the SUBJECT of an announcement ("HDFC Bank announces 20% off", "HDFC Bank's festive
sale") and neither the author nor its organization is named anywhere in the post.

Allowed (co-branded): the author's own offer that references a partner ("₹50 cashback on Swiggy
orders" from PhonePe: Swiggy is an object, not the announcer), or a joint announcement that
names the author too ("PhonePe x Swiggy launch ..."). The LLM moderation label
`impersonation` is the second line of defence for phrasings this rule doesn't catch.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from app.enums import ModerationDecision, ModerationLabel
from app.routing.entities import AgentDirectory, EntityMatch
from app.safety.rules import RuleHit

# What follows a company name when it is the one announcing.
_ANNOUNCES = re.compile(
    r"(?:'s?\s+(?:new|festive|diwali|exclusive|special|big|mega|biggest|limited)?\s*"
    r"(?:offer|sale|deal|launch|announcement|discount|cashback|scheme)s?\b)|"
    r"\s+(?:is\s+|has\s+|now\s+|today\s+|proudly\s+)*(?:announc\w*|launch\w*|introduc\w*|"
    r"unveil\w*|present\w*|bring\w*|offer(?:s|ing)?|roll\w*\s+out|kick\w*\s+off|start\w*|"
    r"giv\w*)\b",
    re.IGNORECASE,
)
# A company named right after one of these words is an object of the author's own offer.
_OBJECT_WORDS = frozenset(
    {"on", "with", "at", "via", "for", "partner", "partnering", "through", "using", "and", "x"}
)
_PREV_WORD = re.compile(r"(\w+)\W*$")


def _is_subject(text: str, m: EntityMatch) -> bool:
    if not _ANNOUNCES.match(text, m.end):
        return False
    prev = _PREV_WORD.search(text[: m.start])
    return prev is None or prev.group(1).lower() not in _OBJECT_WORDS


def impersonation_hit(
    text: str, directory: AgentDirectory, own_ids: Collection[str]
) -> RuleHit | None:
    """`own_ids`: the author's agent id plus every agent of the same organization."""
    matches = directory.find_in_text(text)
    if any(m.agent_id in own_ids for m in matches):
        return None  # the author (or its organization) is named: own or co-branded post
    for m in matches:
        if _is_subject(text, m):
            return RuleHit(
                "impersonation",
                ModerationLabel.IMPERSONATION,
                ModerationDecision.BLOCK,
                f"presents {m.surface}'s offer or announcement as your own; post about your "
                "own organization (co-branded offers must name you)",
            )
    return None
