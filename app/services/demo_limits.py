"""Caps on public demo posts: N per hour across all visitors, M per hour per client IP.

In memory, sliding one-hour window. Correct for the demo deployment, which runs exactly one
process (Render free tier, one uvicorn worker); counts reset when the process restarts, which on
the free tier only happens after 15 idle minutes. Multi-process deployments would move this into
Postgres like the per-agent buckets (app/safety/rate_limit.py). IPs are kept only as salted
hashes, in memory, for an hour.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

WINDOW = timedelta(hours=1)


class DemoLimitError(Exception):
    """A cap is reached; `scope` is "global" or "ip"."""

    def __init__(self, scope: str, limit: int, retry_after: float) -> None:
        self.scope = scope
        self.limit = limit
        self.retry_after = max(1, math.ceil(retry_after))
        who = "the demo as a whole" if scope == "global" else "your network"
        super().__init__(
            f"Demo posting limit reached: {limit} posts per hour for {who}. "
            f"Try again in about {max(1, math.ceil(self.retry_after / 60))} min."
        )


class DemoPostLimiter:
    def __init__(
        self,
        per_hour: int,
        per_ip_per_hour: int,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.per_hour = per_hour
        self.per_ip_per_hour = per_ip_per_hour
        self._clock = clock
        self._lock = threading.Lock()
        self._salt = secrets.token_bytes(16)
        self._all: deque[datetime] = deque()
        self._by_ip: dict[str, deque[datetime]] = {}

    def _key(self, ip: str) -> str:
        return hashlib.sha256(self._salt + ip.encode()).hexdigest()[:24]

    def _prune(self, q: deque[datetime], now: datetime) -> None:
        while q and now - q[0] >= WINDOW:
            q.popleft()

    def check_and_record(self, ip: str) -> None:
        """Count one attempt for `ip` (rejected posts count too), or raise DemoLimitError."""
        now = self._clock()
        key = self._key(ip)
        with self._lock:
            self._prune(self._all, now)
            mine = self._by_ip.setdefault(key, deque())
            self._prune(mine, now)
            if len(mine) >= self.per_ip_per_hour:
                raise DemoLimitError(
                    "ip", self.per_ip_per_hour, (mine[0] + WINDOW - now).total_seconds()
                )
            if len(self._all) >= self.per_hour:
                raise DemoLimitError(
                    "global", self.per_hour, (self._all[0] + WINDOW - now).total_seconds()
                )
            self._all.append(now)
            mine.append(now)
            for k in [k for k, q in self._by_ip.items() if not q]:  # forget idle IPs
                del self._by_ip[k]

    def usage(self) -> tuple[int, int]:
        """(posts in the last hour, global cap)."""
        now = self._clock()
        with self._lock:
            self._prune(self._all, now)
            return len(self._all), self.per_hour

    def reset(self) -> None:
        with self._lock:
            self._all.clear()
            self._by_ip.clear()
