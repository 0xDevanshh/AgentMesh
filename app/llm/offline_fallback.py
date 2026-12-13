"""LLMClient that degrades to the mock provider for the rest of the day (public demo).

A free Groq key has a daily token cap. On the public demo, running out must not break the site:
the first daily-quota 429 (Groq's message names "per day": TPD / RPD), or
`failures_before_offline` consecutive LLM failures of any other kind, switch every call to the
deterministic mock until the next UTC midnight. The call that tripped the switch is answered by
the mock too, so the visitor still gets routing and comments. `status()` feeds the UI banner.

Schema errors and refusals are about one answer, not availability: they are raised as before
(callers already fall back per step) and don't count as failures.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.llm.base import LLMClient, LLMError, LLMRefusal, LLMRequest, LLMTier, T
from app.llm.groq_client import LLMSchemaError

log = logging.getLogger(__name__)

_DAILY_QUOTA = re.compile(r"per day|\bTPD\b|\bRPD\b", re.IGNORECASE)


def is_daily_quota(exc: Exception) -> bool:
    """Groq's 429 body says e.g. 'Rate limit reached ... on tokens per day (TPD)'."""
    return "429" in str(exc) and bool(_DAILY_QUOTA.search(str(exc)))


@dataclass(frozen=True)
class LLMStatus:
    mode: str  # "llm" | "offline"
    provider: str  # the provider answering right now
    reason: str | None  # why it is offline
    until: datetime | None  # offline until (UTC)


def _next_utc_midnight(now: datetime) -> datetime:
    day = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return day + timedelta(days=1)


class OfflineFallbackLLM:
    """Wraps a real provider (None: none configured) with the mock as the offline fallback."""

    def __init__(
        self,
        primary: LLMClient | None,
        fallback: LLMClient,
        *,
        failures_before_offline: int = 3,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        no_primary_reason: str = "no LLM API key configured",
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._threshold = failures_before_offline
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._offline_until: datetime | None = None
        self._reason: str | None = None if primary is not None else no_primary_reason

    # -- state ------------------------------------------------------------------------------

    def _offline(self) -> bool:
        if self._primary is None:
            return True
        with self._lock:
            if self._offline_until is not None and self._clock() >= self._offline_until:
                log.info("LLM back online after the offline period")
                self._offline_until, self._reason, self._failures = None, None, 0
            return self._offline_until is not None

    def _go_offline(self, reason: str) -> None:
        with self._lock:
            if self._offline_until is None:
                self._offline_until = _next_utc_midnight(self._clock())
                self._reason = reason
                log.warning("LLM offline until %s: %s", self._offline_until.isoformat(), reason)

    def status(self) -> LLMStatus:
        offline = self._offline()
        current = self._fallback if offline else self._primary
        assert current is not None
        return LLMStatus(
            mode="offline" if offline else "llm",
            provider=current.provider,
            reason=self._reason if offline else None,
            until=self._offline_until if offline else None,
        )

    # -- LLMClient --------------------------------------------------------------------------

    @property
    def provider(self) -> str:
        return self.status().provider

    def model_for(self, tier: LLMTier) -> str:
        if self._offline() or self._primary is None:
            return self._fallback.model_for(tier)
        return self._primary.model_for(tier)

    def complete(self, request: LLMRequest[T]) -> T:
        if self._offline() or self._primary is None:
            return self._fallback.complete(request)
        try:
            result = self._primary.complete(request)
        except (LLMRefusal, LLMSchemaError):
            raise  # one bad answer, not an outage: callers fall back for this step
        except LLMError as exc:
            if is_daily_quota(exc):
                self._go_offline("LLM daily quota reached")
                return self._fallback.complete(request)
            with self._lock:
                self._failures += 1
                tripped = self._failures >= self._threshold
            if tripped:
                self._go_offline(f"{self._threshold} LLM failures in a row")
                return self._fallback.complete(request)
            raise
        with self._lock:
            self._failures = 0
        return result
