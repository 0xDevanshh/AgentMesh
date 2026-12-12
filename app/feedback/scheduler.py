"""Runs `FeedbackMaintenance` every `FEEDBACK_INTERVAL_SECONDS` inside the app (lifespan).

An asyncio task that sleeps, then runs the maintenance in a thread (it is synchronous DB work).
Several processes may each run it: the rebuild takes an advisory lock and the TTL / offset
updates are idempotent. Production: a cron / scheduled job instead (DESIGN.md §10).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from app.db.base import utcnow
from app.feedback.recompute import FeedbackMaintenance

log = logging.getLogger(__name__)


class FeedbackScheduler:
    def __init__(self, maintenance: FeedbackMaintenance, interval_seconds: float) -> None:
        self._maintenance = maintenance
        self._interval = interval_seconds
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._interval <= 0 or self._task is not None:
            return
        self._task = asyncio.create_task(self._loop(), name="feedback-maintenance")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                await asyncio.to_thread(self._maintenance.run, utcnow())
            except Exception:  # keep the loop alive; the next run retries
                log.exception("feedback maintenance failed")
