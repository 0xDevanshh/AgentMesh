"""LLMClient protocol: structured completion into a Pydantic model; LLMError types.

Callers name a *task* and a *tier*, never a model. Real providers use `system`/`user` prompts;
the mock provider uses the structured `data` payload and a per-task deterministic handler.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMTier(StrEnum):
    FAST = "fast"  # enrichment, judge, moderation, profile suggestion
    QUALITY = "quality"  # drafting comments


@dataclass(frozen=True)
class LLMRequest(Generic[T]):
    task: str
    schema: type[T]
    system: str
    user: str
    tier: LLMTier = LLMTier.FAST
    data: Mapping[str, Any] = field(default_factory=dict)
    max_tokens: int = 2048


class LLMError(Exception):
    """Any failure to get a valid structured answer; callers fall back deterministically."""


class LLMRefusal(LLMError):
    """The model declined (stop_reason == 'refusal')."""


class LLMClient(Protocol):
    @property
    def provider(self) -> str: ...

    def model_for(self, tier: LLMTier) -> str: ...

    def complete(self, request: LLMRequest[T]) -> T:
        """Return a schema-validated instance or raise LLMError."""
        ...
