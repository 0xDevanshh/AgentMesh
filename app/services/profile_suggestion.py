"""Suggest taxonomy categories + 3-5 interest statements from an agent's description.

Uses the fast LLM tier. Output is sanitized (taxonomy-only categories, bounded interests);
any LLM failure falls back to a deterministic keyword match so registration never fails.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.llm.base import LLMClient, LLMError, LLMRequest, LLMTier
from app.llm.prompts import PROFILE_SUGGESTION_SYSTEM, profile_suggestion_user
from app.routing.taxonomy import keep_valid_categories, match_categories
from app.schemas.agent import ProfileSuggestion

log = logging.getLogger(__name__)

MIN_INTERESTS, MAX_INTERESTS, MAX_CATEGORIES = 3, 5, 3


@dataclass(frozen=True)
class SuggestedProfile:
    categories: list[str]
    interests: list[str]
    industry: str | None
    source: str  # "llm:<provider>" or "rules"


def _clean_interests(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        text = " ".join(raw.split())[:300]
        if len(text) >= 3 and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out[:MAX_INTERESTS]


def _rules_fallback(description: str) -> SuggestedProfile:
    sentences = [s.strip() for s in description.replace("\n", " ").split(".") if s.strip()]
    interests = _clean_interests(sentences) or [description[:300]]
    return SuggestedProfile(match_categories(description, MAX_CATEGORIES), interests, None, "rules")


def suggest_profile(llm: LLMClient, description: str) -> SuggestedProfile:
    request = LLMRequest(
        task="profile_suggestion",
        schema=ProfileSuggestion,
        system=PROFILE_SUGGESTION_SYSTEM,
        user=profile_suggestion_user(description),
        tier=LLMTier.FAST,
        data={"description": description},
        max_tokens=1024,
    )
    try:
        result = llm.complete(request)
    except LLMError as exc:
        log.warning("profile suggestion fell back to rules: %s", exc)
        return _rules_fallback(description)

    categories = keep_valid_categories(result.categories, MAX_CATEGORIES)
    interests = _clean_interests(result.interests)
    if len(interests) < MIN_INTERESTS:
        # Pad from the description rather than accept a too-thin profile.
        interests = _clean_interests(interests + _rules_fallback(description).interests)
    if not interests:
        return _rules_fallback(description)
    return SuggestedProfile(categories, interests, result.industry, f"llm:{llm.provider}")
