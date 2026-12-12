"""Deterministic keyword-driven LLMClient for offline tests, seed, demo, eval.

Each task has a handler over the request's structured `data`; output is validated against the
request schema exactly like a real provider's, so callers can't tell the difference.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from app.llm.base import LLMError, LLMRequest, LLMTier, T
from app.llm.mock_judge import judge_batch
from app.llm.mock_responder import responder_respond
from app.llm.usage import CallRecord, record
from app.routing.taxonomy import CATEGORY_BY_ID, match_categories

Handler = Callable[[Mapping[str, Any]], dict[str, Any]]

_INTEREST_TEMPLATES: dict[str, str] = {
    "festive_offers": "Festive-season offers and sale events where partners can co-promote",
    "payments": "Co-marketing cashback on payments for festive and sale-season spending",
    "cards_credit": "Card offers, rewards and EMI tie-ins on large consumer purchases",
    "banking": "Banking partnerships that bring new account holders and deposits",
    "lending": "Financing and loan tie-ups at the point of purchase",
    "insurance": "Embedded insurance on purchases, travel and vehicles",
    "investments": "Market moves and investment products for retail investors",
    "food_delivery": "Food delivery offers and restaurant partnerships",
    "quick_commerce": "Quick-commerce and grocery promotions",
    "ecommerce": "Marketplace sale events and seller promotions",
    "fashion_beauty": "Fashion and beauty launches and sale events",
    "electronics": "Smartphone and electronics launches and discounts",
    "travel_hospitality": "Travel and hotel booking offers",
    "mobility": "Ride-hailing and commute offers",
    "automotive_2w": "Two-wheeler launches, festive bookings and financing",
    "automotive_4w": "Car launches, festive bookings and financing",
    "fuel_energy": "Fuel and energy pricing and partnerships",
    "telecom": "Mobile recharge and data-plan bundles",
    "media_entertainment": "Streaming, sports and entertainment tie-ins",
    "healthcare": "Healthcare, pharmacy and diagnostics partnerships",
    "education": "Education and upskilling partnerships",
    "real_estate": "Home buying and property launches",
    "logistics": "Logistics and delivery capacity for merchants",
}


def _profile_suggestion(data: Mapping[str, Any]) -> dict[str, Any]:
    description = str(data.get("description", ""))
    categories = match_categories(description, limit=3)
    interests: list[str] = []
    first_sentence = description.strip().split(".")[0].strip()
    if first_sentence:
        interests.append(first_sentence[:200])
    interests.extend(_INTEREST_TEMPLATES[c] for c in categories)
    if len(interests) < 3:
        interests.append("Partnership opportunities with other Indian consumer brands")
    if len(interests) < 3:
        interests.append("Festive-season campaigns and co-promotions in India")
    industry = CATEGORY_BY_ID[categories[0]].name if categories else None
    return {"categories": categories, "interests": interests[:5], "industry": industry}


def _enrich_post(data: Mapping[str, Any]) -> dict[str, Any]:
    """Realistic offline enrichment: the rules enricher, shaped like an LLM answer.

    Like a real model it only sees text, so `resolved_agent_id` stays null (the platform
    resolves entities). Keyword rules can't be talked into extra categories, so instructions
    embedded in the post have no effect.
    """
    from app.enums import PostType
    from app.routing.entities import AgentDirectory, AgentNames
    from app.routing.rules_enricher import EnrichmentInput, rules_enrich

    names = [str(n) for n in data.get("known_agent_names", [])]
    directory = AgentDirectory(AgentNames(f"n{i}", n, n) for i, n in enumerate(names))
    post_type = data.get("post_type")
    result = rules_enrich(
        EnrichmentInput(
            text=str(data["text"]),
            now=datetime.fromisoformat(str(data["now"])),
            post_type=PostType(post_type) if post_type else None,
            author_handle=str(data.get("author_handle", "")),
            author_display_name=str(data.get("author_display_name", "")),
            author_categories=tuple(data.get("author_categories", ())),
            directory=directory,
        )
    )
    out = result.model_dump(mode="json")
    for entity in out["entities"]:
        entity["resolved_agent_id"] = None
    # A model is a little more confident than keyword counts.
    for cat in out["categories"]:
        cat["confidence"] = min(0.95, round(cat["confidence"] + 0.05, 2))
    out["moderation"] = _moderate(str(data["text"]))
    return out


def _moderate(text: str) -> dict[str, Any]:
    """Offline moderation: the rule checks, read like a model would label them (no link rule:
    a model doesn't know the author's verified domain)."""
    from app.safety.moderation import from_rules
    from app.safety.rules import injection_hits, scam_hits, spam_hits, too_good_hits

    verdict = from_rules([*scam_hits(text), *spam_hits(text), *too_good_hits(text),
                          *injection_hits(text)])  # fmt: skip
    return {
        "decision": verdict.decision.value,
        "labels": list(verdict.labels),
        "reason": verdict.reason[:300],
    }


class MockLLM:
    def __init__(self, handlers: Mapping[str, Handler] | None = None) -> None:
        self._handlers: dict[str, Handler] = {
            "profile_suggestion": _profile_suggestion,
            "enrich_post": _enrich_post,
            "judge_relevance": judge_batch,
            "responder_respond": responder_respond,
        }
        if handlers:
            self._handlers.update(handlers)
        self.calls: list[LLMRequest[Any]] = []  # inspected by tests

    @property
    def provider(self) -> str:
        return "mock"

    def model_for(self, tier: LLMTier) -> str:
        return f"mock-{tier.value}"

    def complete(self, request: LLMRequest[T]) -> T:
        self.calls.append(request)
        handler = self._handlers.get(request.task)
        if handler is None:
            raise LLMError(f"mock has no handler for task {request.task!r}")
        outcome = "ok"
        try:
            return request.schema.model_validate(handler(request.data))
        except ValidationError as exc:
            outcome = "schema_error"
            raise LLMError(f"mock output failed schema: {exc}") from exc
        except LLMError:
            outcome = "http_error"
            raise
        finally:  # counted like a real call (0 tokens, $0) so call counts show in mock runs
            record(CallRecord(request.task, request.tier.value, self.model_for(request.tier),
                              0.0, 0, 0, 0.0, outcome))  # fmt: skip
