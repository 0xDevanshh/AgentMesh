"""Client-side rate limiting for an LLM provider: one token bucket pair per model.

Groq's free tier allows ~8K tokens/min on gpt-oss-20b, and one post's calls can exceed that in
seconds. Instead of sending and getting 429s, each call first *waits* for capacity:

- Two buckets per model, refilled continuously: requests/min and tokens/min.
- A call's cost is estimated before sending (prompt chars / 4 + its expected output tokens) and
  corrected afterwards with the real usage (`settle`), so the bucket tracks what the provider
  counts.
- Provider headers correct the bucket when present (`observe`): `x-ratelimit-remaining-tokens`
  lowers the token level, `x-ratelimit-reset-tokens` says when it refills; requests are blocked
  until `x-ratelimit-reset-requests` when `x-ratelimit-remaining-requests` hits 0.
- A call waits at most `max_wait` seconds in total; beyond that `WaitBudgetExceeded` is raised and
  the caller falls back deterministically.

Per process only (like the semaphore): several worker processes would need a shared limiter
(Redis) or a split of the quota.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

MIN_SLEEP = 0.05

_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?"
                       r"(?:(\d+(?:\.\d+)?)ms)?$")  # fmt: skip


class WaitBudgetExceeded(Exception):
    """Getting capacity would take longer than the call's wait budget."""

    def __init__(self, needed: float, waited: float) -> None:
        super().__init__(f"rate limit: needs {needed:.1f} s more after waiting {waited:.1f} s")
        self.needed = needed
        self.waited = waited


def parse_duration(raw: str | None) -> float | None:
    """Groq-style durations: '7.66s', '2m59.56s', '1h2m', '120ms', or plain seconds."""
    if not raw:
        return None
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    m = _DURATION.match(raw)
    if not m or not any(m.groups()):
        return None
    h, mins, s, msec = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mins * 60 + s + msec / 1000


@dataclass
class _Bucket:
    capacity: float
    per_second: float
    level: float
    updated: float

    def refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.per_second)
        self.updated = now

    def wait_for(self, amount: float) -> float:
        """Seconds until `amount` is available (0 if it is)."""
        missing = amount - self.level
        return 0.0 if missing <= 0 else missing / self.per_second


class ModelLimiter:
    """Requests/min + tokens/min buckets for one model. Thread-safe."""

    def __init__(
        self,
        *,
        rpm: int,
        tpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        now = clock()
        self._req = _Bucket(float(rpm), rpm / 60.0, float(rpm), now)
        self._tok = _Bucket(float(tpm), tpm / 60.0, float(tpm), now)
        self._blocked_until = 0.0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    @property
    def tokens_available(self) -> float:
        with self._lock:
            self._tok.refill(self._clock())
            return self._tok.level

    def acquire(self, tokens: int, max_wait: float) -> float:
        """Block until one request and `tokens` tokens are available; returns seconds waited.

        Raises WaitBudgetExceeded when the remaining wait would exceed `max_wait`.
        """
        want = min(float(tokens), self._tok.capacity)  # a call bigger than a minute still runs
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._req.refill(now)
                self._tok.refill(now)
                need = max(
                    self._req.wait_for(1.0),
                    self._tok.wait_for(want),
                    self._blocked_until - now,
                )
                if need <= 0:
                    self._req.level -= 1.0
                    self._tok.level -= want
                    return waited
            if waited + need > max_wait:
                raise WaitBudgetExceeded(need, waited)
            pause = max(MIN_SLEEP, need)
            self._sleep(pause)
            waited += pause

    def settle(self, estimated: int, actual: int) -> None:
        """Charge (or refund) the difference between the estimate and the real usage."""
        if actual <= 0:
            return
        with self._lock:
            self._tok.refill(self._clock())
            self._tok.level = min(self._tok.capacity, self._tok.level - (actual - estimated))

    def observe(self, headers: Mapping[str, str]) -> None:
        """Correct the buckets from the provider's x-ratelimit-* headers (when present)."""
        remaining_tokens = _int(headers.get("x-ratelimit-remaining-tokens"))
        remaining_requests = _int(headers.get("x-ratelimit-remaining-requests"))
        reset_requests = parse_duration(headers.get("x-ratelimit-reset-requests"))
        with self._lock:
            now = self._clock()
            self._tok.refill(now)
            if remaining_tokens is not None:
                self._tok.level = min(self._tok.level, float(remaining_tokens))
            if remaining_requests == 0 and reset_requests:
                self._blocked_until = max(self._blocked_until, now + reset_requests)

    def penalize(self, seconds: float) -> None:
        """After a 429: nobody sends to this model for `seconds` (the provider's Retry-After)."""
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + seconds)


def estimate_tokens(prompt_chars: int, max_output_tokens: int) -> int:
    """Prompt chars / 4 (a rough tokens-per-char ratio) + the expected output."""
    return prompt_chars // 4 + max_output_tokens


def _int(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None
