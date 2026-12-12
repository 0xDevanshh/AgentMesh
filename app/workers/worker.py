"""Async in-process worker: N asyncio loops draining the SQL job queue.

Handlers are synchronous (DB, embeddings, LLM SDK), so each job runs in a thread via
`asyncio.to_thread`; the event loop stays free for HTTP. Started/stopped by the app lifespan.
Wake-ups: `notify()` (after an enqueue in this process commits) or polling with idle backoff:
1 s after work, doubling while idle up to 15 s, so an idle server stops querying often enough to
let Neon suspend its compute. Jobs enqueued by another process (or delayed retries) are picked up
within the current backoff interval. Production: LISTEN/NOTIFY on a direct (non-pooled)
connection, or the Kafka / Redis Streams path (DESIGN.md §10).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from app.workers.queue import SQLJobQueue

log = logging.getLogger(__name__)


class AsyncWorker:
    def __init__(
        self,
        queue: SQLJobQueue,
        *,
        concurrency: int = 2,
        idle_min_seconds: float = 1.0,
        idle_max_seconds: float = 15.0,
    ) -> None:
        self._queue = queue
        self._concurrency = max(1, concurrency)
        self._idle_min = idle_min_seconds
        self._idle_max = max(idle_min_seconds, idle_max_seconds)
        self._tasks: list[asyncio.Task[None]] = []
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping = False

    @property
    def running(self) -> bool:
        return bool(self._tasks)

    def _notify_threadsafe(self) -> None:
        # Called from request threads and worker threads.
        if self._loop is not None and self._wake is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._wake.set)

    async def start(self) -> None:
        if self._tasks:
            return
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._stopping = False
        self._queue.set_notifier(self._notify_threadsafe)
        self._tasks = [
            asyncio.create_task(self._run(i), name=f"job-worker-{i}")
            for i in range(self._concurrency)
        ]
        log.info("started %d job workers", self._concurrency)

    async def stop(self, timeout: float = 10.0) -> None:
        """Stop taking new jobs; let in-flight jobs finish (up to `timeout`)."""
        self._stopping = True
        self._queue.set_notifier(None)
        if self._wake is not None:
            self._wake.set()
        if self._tasks:
            _, pending = await asyncio.wait(self._tasks, timeout=timeout)
            for task in pending:  # still running after timeout: recover_stale picks it up
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._tasks = []
        log.info("job workers stopped")

    def next_delay(self, current: float, did_work: bool) -> float:
        """Idle backoff: reset after work, otherwise double up to the max."""
        return self._idle_min if did_work else min(self._idle_max, current * 2)

    async def _run(self, n: int) -> None:
        assert self._wake is not None
        delay = self._idle_min
        while not self._stopping:
            # Clear before looking for work so a notify() during run_one isn't lost.
            self._wake.clear()
            try:
                did_work = await asyncio.to_thread(self._queue.run_one)
            except Exception:  # never let one bad job kill the loop
                log.exception("worker %d: unexpected error", n)
                did_work = False
            if did_work or self._stopping:
                delay = self._idle_min
                continue
            woken = False
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=delay)
                woken = True
            # A notify() means work was just enqueued: poll eagerly again.
            delay = self._idle_min if woken else self.next_delay(delay, did_work=False)
