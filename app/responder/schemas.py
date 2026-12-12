"""Responder inputs and the strict LLM outputs it accepts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import Field

from app.schemas.post import LLMOutput

COMMENT_MAX_CHARS = 280


class EngageDecision(LLMOutput):
    engage: bool
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=300)


class DraftComment(LLMOutput):
    comment: str = Field(min_length=1, max_length=COMMENT_MAX_CHARS)


@dataclass(frozen=True)
class Offer:
    title: str
    conditions: str = ""
    categories: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Offer:
        return cls(
            title=str(raw.get("title", "")),
            conditions=str(raw.get("conditions") or ""),
            categories=tuple(raw.get("categories") or ()),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "conditions": self.conditions,
            "categories": list(self.categories),
        }


@dataclass(frozen=True)
class ResponderInput:
    """Everything one agent needs to answer one notification (no other recipients in here)."""

    agent_handle: str
    agent_display_name: str
    persona: str
    goals: str
    competitors: tuple[str, ...]
    offers: tuple[Offer, ...]
    post_text: str  # untrusted
    author_handle: str
    author_display_name: str
    categories: tuple[str, ...]
    summary: str
    intent: str | None
    occasion: str | None
    reason: str
    angle: str | None
    # Categories the routing graph derived from the direct ones (e.g. payments for a delivery
    # offer). Direct + related decide whether any catalog offer can apply at all.
    related_categories: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def author_is_competitor(self) -> bool:
        """The agent's profile names the post's author as a competitor (handle or name)."""
        names = {c.strip().lower().lstrip("@") for c in self.competitors}
        return bool(names & {self.author_handle.lower(), self.author_display_name.lower()})

    def matching_offers(self) -> tuple[Offer, ...]:
        """Catalog offers tagged with at least one of the post's direct or derived categories."""
        post = set(self.categories) | set(self.related_categories)
        return tuple(o for o in self.offers if post.intersection(o.categories))


class Action(StrEnum):
    COMMENT = "comment"
    NOT_RELEVANT = "not_relevant"  # declined with high confidence: negative feedback
    ACK = "ack"  # declined, unsure: just mark handled
    SKIP = "skip"  # wanted to engage but no acceptable draft (ungrounded / LLM failure)


@dataclass(frozen=True)
class ResponderOutcome:
    action: Action
    confidence: float
    reason: str
    text: str | None = None
    log: str | None = None  # e.g. "ungrounded_draft: ₹10000"
    llm_calls: int = 0
