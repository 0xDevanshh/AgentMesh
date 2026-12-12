"""Retry policy for webhook delivery: exponential backoff with jitter, Retry-After, give-up rules.

Attempt n (1-based) failing schedules attempt n+1 after BASE_SCHEDULE[n-1] seconds, ±20 % jitter
(spreads retries from many senders without full jitter's risk of retrying a 6 h wait after 1 s):
10 s, 1 min, 10 min, 1 h, 6 h -> 6 attempts over roughly 7 h. A Retry-After header (seconds or an
HTTP date) on 429 / 503 replaces the backoff, clamped to [1 s, 6 h].

Retryable: network errors and timeouts, 5xx, 408 and 429. Any other 4xx means the receiver
rejected the request itself, so it dead-letters at once (retrying can't fix it). An SSRF-guard
block at delivery time also dead-letters at once.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

BASE_SCHEDULE: tuple[float, ...] = (10.0, 60.0, 600.0, 3600.0, 6 * 3600.0)
MAX_RETRY_AFTER_SECONDS = 6 * 3600.0
RETRYABLE_4XX = frozenset({408, 429})


def is_retryable(status_code: int | None) -> bool:
    """None = no HTTP response (connect error, timeout): retryable."""
    if status_code is None:
        return True
    return status_code >= 500 or status_code in RETRYABLE_4XX


def parse_retry_after(value: str | None, now: datetime) -> float | None:
    """Seconds to wait from a Retry-After header (delta-seconds or HTTP-date), or None."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        seconds = float(value)
    else:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - now).total_seconds()
    return min(max(seconds, 1.0), MAX_RETRY_AFTER_SECONDS)


@dataclass
class RetryPolicy:
    max_attempts: int = 6
    schedule: tuple[float, ...] = BASE_SCHEDULE
    jitter: float = 0.2
    rng: random.Random = field(default_factory=random.Random)

    def gives_up(self, attempt: int, status_code: int | None) -> bool:
        """After attempt `attempt` failed with `status_code`: dead-letter instead of retrying?"""
        return attempt >= self.max_attempts or not is_retryable(status_code)

    def delay_after(self, attempt: int, retry_after: float | None = None) -> float:
        """Seconds before attempt `attempt + 1`."""
        if retry_after is not None:
            return retry_after
        base = self.schedule[min(attempt, len(self.schedule)) - 1]
        return base * self.rng.uniform(1 - self.jitter, 1 + self.jitter)
