"""SQL job queue: chaining, retries, permanent failure, crash recovery."""

from __future__ import annotations

import functools
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Job
from app.enums import JobStatus
from app.workers.queue import JobContext, SQLJobQueue


@pytest.fixture
def sf(session_factory: sessionmaker[Session]) -> sessionmaker[Session]:
    return session_factory


QueueFactory = Callable[..., SQLJobQueue]


@pytest.fixture
def make_queue(
    sf: sessionmaker[Session], autocommit_session_factory: sessionmaker[Session]
) -> QueueFactory:
    """Queues wired like production: claims and autocommit jobs skip BEGIN/COMMIT (in tests:
    SAVEPOINT/RELEASE), so each claim is one round trip."""
    return functools.partial(SQLJobQueue, sf, autocommit_session_factory=autocommit_session_factory)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 11, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def enqueue(sf: sessionmaker[Session], q: SQLJobQueue, type_: str, **payload: Any) -> str:
    with sf() as s:
        job = q.enqueue(s, type_, dict(payload), subject_id="subj")
        s.commit()
        return job.id


def job(sf: sessionmaker[Session], job_id: str) -> Job:
    with sf() as s:
        j = s.get(Job, job_id)
        assert j is not None
        return j


def test_chain_runs_in_order(sf: sessionmaker[Session], make_queue: QueueFactory) -> None:
    q = make_queue()
    seen: list[str] = []

    def first(ctx: JobContext, p: dict[str, Any]) -> None:
        seen.append("first")
        ctx.enqueue("second", {"n": p["n"] + 1}, subject_id="subj")

    def second(ctx: JobContext, p: dict[str, Any]) -> None:
        seen.append(f"second:{p['n']}")

    q.register("first", first)
    q.register("second", second)
    enqueue(sf, q, "first", n=1)
    assert q.run_until_idle() == 2
    assert seen == ["first", "second:2"]
    assert q.counts() == {"done": 2}


def test_retries_then_succeeds(sf: sessionmaker[Session], make_queue: QueueFactory) -> None:
    q = make_queue(max_attempts=3)
    calls = {"n": 0}

    def flaky(ctx: JobContext, p: dict[str, Any]) -> None:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError(f"boom {calls['n']}")

    q.register("flaky", flaky)
    jid = enqueue(sf, q, "flaky")
    q.run_until_idle()
    j = job(sf, jid)
    assert j.status == JobStatus.DONE and j.attempts == 3 and j.last_error is None


def test_permanent_failure_keeps_error_and_calls_hook(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue(max_attempts=3)
    failed: list[tuple[dict[str, Any], str]] = []

    def broken(ctx: JobContext, p: dict[str, Any]) -> None:
        raise ValueError("enrichment exploded")

    q.register("broken", broken, on_failed=lambda s, p, err: failed.append((p, err)))
    jid = enqueue(sf, q, "broken", post_id="p1")
    assert q.run_until_idle() == 3
    j = job(sf, jid)
    assert j.status == JobStatus.FAILED and j.attempts == 3
    assert j.last_error == "ValueError: enrichment exploded"
    assert failed == [({"post_id": "p1"}, "ValueError: enrichment exploded")]


def test_failed_attempt_rolls_back_handler_writes(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue(max_attempts=1)

    def half_done(ctx: JobContext, p: dict[str, Any]) -> None:
        ctx.enqueue("noop", {}, subject_id="subj")  # would-be next stage
        raise RuntimeError("crash after scheduling")

    q.register("half_done", half_done)
    q.register("noop", lambda ctx, p: None)
    enqueue(sf, q, "half_done")
    q.run_until_idle()
    assert q.counts() == {"failed": 1}  # the follow-up job never committed


def test_backoff_delays_retries_in_async_mode(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    clock = Clock()
    q = make_queue(max_attempts=3, retry_base_seconds=2.0, clock=clock)
    q.register("fail", lambda ctx, p: (_ for _ in ()).throw(RuntimeError("x")))
    jid = enqueue(sf, q, "fail")
    assert q.run_one() is True
    assert job(sf, jid).run_after == clock.now + timedelta(seconds=2)
    assert q.run_one() is False  # not due yet
    clock.now += timedelta(seconds=2)
    assert q.run_one() is True
    assert job(sf, jid).run_after == clock.now + timedelta(seconds=4)  # exponential


def test_recover_stale_requeues_running_jobs(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue(max_attempts=3)
    q.register("work", lambda ctx, p: None)
    a = enqueue(sf, q, "work")
    b = enqueue(sf, q, "work")
    with sf() as s:  # simulate a crash: both claimed, b already on its last attempt
        for jid, attempts in ((a, 1), (b, 3)):
            j = s.get(Job, jid)
            assert j is not None
            j.status, j.attempts = JobStatus.RUNNING, attempts
        s.commit()
    assert q.recover_stale() == 1
    assert job(sf, a).status == JobStatus.QUEUED
    assert job(sf, b).status == JobStatus.FAILED
    q.run_until_idle()
    assert job(sf, a).status == JobStatus.DONE


def test_unknown_job_type_rejected_at_enqueue(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue()
    with sf() as s, pytest.raises(ValueError):
        q.enqueue(s, "nope", {})


def test_run_until_idle_guards_against_infinite_chains(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue()
    q.register("loop", lambda ctx, p: ctx.enqueue("loop", {}))
    enqueue(sf, q, "loop")
    with pytest.raises(RuntimeError, match="job loop"):
        q.run_until_idle(max_jobs=6)


def test_concurrent_workers_claim_each_job_exactly_once(
    committed_db: sessionmaker[Session],
) -> None:
    """FOR UPDATE SKIP LOCKED: 4 workers on separate connections, 12 jobs, no double claims."""
    import threading
    import time
    from collections import Counter

    q = SQLJobQueue(committed_db, max_attempts=1)
    ran: list[str] = []
    lock = threading.Lock()

    def work(ctx: JobContext, p: dict[str, Any]) -> None:
        time.sleep(0.05)  # hold the claim long enough for others to race for it
        with lock:
            ran.append(p["n"])

    q.register("work", work)
    with committed_db() as s:
        for n in range(12):
            q.enqueue(s, "work", {"n": str(n)})
        s.commit()

    def worker() -> None:
        while q.run_one():
            pass

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert sorted(Counter(ran).values()) == [1] * 12  # every job ran exactly once
    assert q.counts() == {"done": 12}


def count_claims(q: SQLJobQueue) -> list[bool]:
    claims: list[bool] = []
    real = q._claim

    def wrapped(include_delayed: bool) -> Any:
        got = real(include_delayed)
        claims.append(got is not None)
        return got

    q._claim = wrapped  # type: ignore[method-assign]
    return claims


def test_chained_followup_is_inserted_claimed_and_runs_without_a_claim(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue()
    q.register("a", lambda ctx, p: ctx.enqueue("b", {}, subject_id="subj"))
    q.register("b", lambda ctx, p: ctx.enqueue("c", {}, subject_id="subj"))
    q.register("c", lambda ctx, p: None)
    claims = count_claims(q)
    enqueue(sf, q, "a")
    assert q.run_until_idle() == 3
    assert claims == [True, False]  # one real claim for "a", then the final empty poll
    with sf() as s:
        jobs = q.jobs_for(s, "subj")
    assert [(j.type, j.status, j.attempts) for j in jobs] == [
        ("a", JobStatus.DONE, 1), ("b", JobStatus.DONE, 1), ("c", JobStatus.DONE, 1)
    ]  # fmt: skip


def test_chained_followup_still_retries_on_its_own(
    sf: sessionmaker[Session], make_queue: QueueFactory
) -> None:
    q = make_queue(max_attempts=3)
    calls = {"b": 0}

    def b(ctx: JobContext, p: dict[str, Any]) -> None:
        calls["b"] += 1
        if calls["b"] == 1:
            raise RuntimeError("transient")

    q.register("a", lambda ctx, p: ctx.enqueue("b", {}, subject_id="subj"))
    q.register("b", b)
    enqueue(sf, q, "a")
    q.run_until_idle()
    with sf() as s:
        jobs = {j.type: j for j in q.jobs_for(s, "subj")}
    assert jobs["a"].status == JobStatus.DONE and jobs["a"].attempts == 1
    assert jobs["b"].status == JobStatus.DONE and jobs["b"].attempts == 2


def test_deferred_writes_commit_atomically_with_completion(
    sf: sessionmaker[Session], autocommit_session_factory: sessionmaker[Session]
) -> None:
    from sqlalchemy import update

    q = SQLJobQueue(sf, autocommit_session_factory=autocommit_session_factory, max_attempts=1)
    q.register("target", lambda ctx, p: None)
    target = enqueue(sf, q, "target")

    def mark(ctx: JobContext, p: dict[str, Any]) -> None:
        ctx.write(update(Job).where(Job.id == target).values(last_error=p["note"]))
        if p.get("fail"):
            raise RuntimeError("after the write was deferred")

    q.register("mark", mark, transactional=False)
    q.register("noop", lambda ctx, p: None)
    with sf() as s:  # enqueue after "target" so "target" isn't claimed first
        s.query(Job).filter(Job.id == target).update({"status": JobStatus.DONE})
        s.commit()
    enqueue(sf, q, "mark", note="failed run", fail=True)
    q.run_until_idle()
    assert job(sf, target).last_error is None  # the write died with the failed attempt
    enqueue(sf, q, "mark", note="ok")
    q.run_until_idle()
    assert job(sf, target).last_error == "ok"


def test_autocommit_job_rejects_orm_writes(
    sf: sessionmaker[Session], autocommit_session_factory: sessionmaker[Session]
) -> None:
    q = SQLJobQueue(sf, autocommit_session_factory=autocommit_session_factory, max_attempts=1)

    def sneaky(ctx: JobContext, p: dict[str, Any]) -> None:
        ctx.session.add(Job(**q.new_job_row("sneaky", {})))

    q.register("sneaky", sneaky, transactional=False)
    jid = enqueue(sf, q, "sneaky")
    q.run_until_idle()
    j = job(sf, jid)
    assert j.status == JobStatus.FAILED
    assert j.last_error is not None and "autocommit job" in j.last_error
    assert q.counts() == {"failed": 1}  # the ORM-added job never reached the database


def test_worker_wakes_on_notify_without_waiting_for_the_poll(
    committed_db: sessionmaker[Session],
) -> None:
    """idle_min is 30 s, so only notify() can explain a pickup within a few seconds."""
    import asyncio
    import time

    from app.workers.worker import AsyncWorker

    q = SQLJobQueue(committed_db)
    q.register("work", lambda ctx, p: None)
    worker = AsyncWorker(q, concurrency=1, idle_min_seconds=30, idle_max_seconds=30)

    async def scenario() -> float:
        await worker.start()
        try:
            await asyncio.sleep(1.0)  # first poll finds nothing; the worker is now waiting
            jid = await asyncio.to_thread(enqueue, committed_db, q, "work")
            t0 = time.perf_counter()
            q.notify()
            while (await asyncio.to_thread(job, committed_db, jid)).status != JobStatus.DONE:
                assert time.perf_counter() - t0 < 10, "worker did not wake up"
                await asyncio.sleep(0.05)
            return time.perf_counter() - t0
        finally:
            await worker.stop()

    elapsed = asyncio.run(scenario())
    print(f"\nnotify -> done: {elapsed * 1000:.0f} ms")
    assert elapsed < 10


def test_worker_idle_backoff_doubles_to_max_and_resets() -> None:
    from app.workers.worker import AsyncWorker

    w = AsyncWorker(SQLJobQueue.__new__(SQLJobQueue), idle_min_seconds=1, idle_max_seconds=15)
    delays, d = [], 1.0
    for _ in range(6):
        d = w.next_delay(d, did_work=False)
        delays.append(d)
    assert delays == [2, 4, 8, 15, 15, 15]
    assert w.next_delay(15, did_work=True) == 1
