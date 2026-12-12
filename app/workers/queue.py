"""Persisted job queue (SQL "outbox") with retries and in-process chaining.

Guarantees (Postgres; any number of worker processes):
- `enqueue` writes the job with the work that scheduled it (a post and its first job commit
  together; a stage's results, its `done` mark and the next stage's job commit together).
- A handler's writes are deferred (`ctx.write`) and run as ONE statement together with the job's
  `done` mark and its follow-up jobs (data-modifying CTEs), so a crash or error before that
  statement leaves no partial effects and the job simply runs again. Handlers must be idempotent
  (at-least-once).
- Claiming is one autocommit statement, `UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP
  LOCKED) RETURNING ...`: concurrent workers never claim the same job or wait on each other.
- Chaining: a follow-up job is inserted already claimed (`running`, attempt 1) by the statement
  that completes its parent, and the same worker runs it next, so a post's moderate -> enrich ->
  route chain pays no separate claims or polls. Each step keeps its own row, status, attempts and
  retries; a failed step is re-queued with backoff like any other job.
- Jobs left `running` by a crash (including a claimed-but-not-started follow-up) are re-queued on
  startup (`recover_stale`). Simplified: with several worker processes, a restarting process also
  re-queues jobs a live peer is running (at-least-once, so harmless, but wasteful); production
  would use a lease (`locked_until`).
- Failures retry with exponential backoff up to `max_attempts`, then become `failed`, with
  `last_error` kept and an optional `on_failed` hook (e.g. mark the post failed).

Round trips per step (Neon is ~135 ms away): autocommit handlers (reads + one write statement)
pay no BEGIN/COMMIT; transactional handlers (`transactional=True`, e.g. route_post, which needs
transaction-local pgvector settings) pay BEGIN + COMMIT around the same single write.

Scale path: Kafka / Redis Streams with the same handler registry (DESIGN.md §10).
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import func, insert, literal, select, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.sql.expression import UpdateBase

from app.db.base import utcnow, uuid7
from app.db.models import Job
from app.enums import JobStatus
from app.llm.usage import metering

log = logging.getLogger(__name__)

DEFAULT_MAX_CHAIN = 20  # follow-ups one worker runs back to back before handing off to the queue


@dataclass(frozen=True)
class ClaimedJob:
    """The job row as returned by the claim (no extra read needed to run it)."""

    id: str
    type: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int
    subject_id: str | None = None


@dataclass
class JobContext:
    session: Session
    job: ClaimedJob
    queue: SQLJobQueue
    writes: list[UpdateBase] = field(default_factory=list)
    followups: list[dict[str, Any]] = field(default_factory=list)
    llm_usage: dict[str, Any] | None = None  # set by the queue after the handler ran

    def release(self) -> None:
        """End the session's transaction and return its connection to the pool.

        Call after the reads and BEFORE any external call (LLM, webhook HTTP, rate-limit wait):
        no transaction or checked-out connection may sit idle across one. The deferred writes
        and the completion open a new, short transaction afterwards. A commit is a no-op for
        an autocommit session (and only releases the SAVEPOINT in tests); handlers must not have
        pending ORM writes here.
        """
        self.session.commit()

    def write(self, statement: UpdateBase) -> None:
        """Defer a Core INSERT/UPDATE/DELETE; it runs atomically with the job's completion.

        Statements become data-modifying CTEs of one statement, so they must not modify the same
        row twice (Postgres would apply only one of the changes).
        """
        self.writes.append(statement)

    def enqueue(
        self,
        type_: str,
        payload: dict[str, Any],
        subject_id: str | None = None,
        *,
        delay_seconds: float = 0.0,
    ) -> str:
        """Schedule a follow-up job, committed with this job's completion. Returns its id.

        A delayed follow-up (`delay_seconds > 0`) is never chained: it waits in the queue until
        its `run_after`, and the claim query skips it until then.
        """
        row = self.queue.new_job_row(
            type_, payload, subject_id=subject_id, delay_seconds=delay_seconds
        )
        self.followups.append(row)
        return str(row["id"])


JobHandler = Callable[[JobContext, dict[str, Any]], None]
FailedHook = Callable[[Session, dict[str, Any], str], None]


@dataclass(frozen=True)
class JobSpec:
    handler: JobHandler
    on_failed: FailedHook | None = None
    # True: the handler's session is a real transaction (BEGIN ... COMMIT) and may also use ORM
    # writes. False: autocommit session for reads; writes only through ctx.write.
    transactional: bool = True


class JobQueue(Protocol):
    def enqueue(
        self,
        session: Session,
        type_: str,
        payload: dict[str, Any],
        *,
        subject_id: str | None = None,
        delay_seconds: float = 0.0,
    ) -> Job: ...

    def notify(self) -> None:
        """Wake workers after the enqueuing transaction committed (no-op in manual mode)."""
        ...


_CLAIM_COLUMNS = (Job.id, Job.type, Job.payload, Job.attempts, Job.max_attempts, Job.subject_id)


class SQLJobQueue:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        autocommit_session_factory: sessionmaker[Session] | None = None,
        max_attempts: int = 3,
        retry_base_seconds: float = 2.0,
        max_chain: int = DEFAULT_MAX_CHAIN,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._sf = session_factory
        self._auto_sf = autocommit_session_factory or session_factory
        self._max_attempts = max_attempts
        self._retry_base = retry_base_seconds
        self._max_chain = max_chain
        self._clock = clock
        self._specs: dict[str, JobSpec] = {}
        self._notifier: Callable[[], None] | None = None

    # ---- registration / wiring ----

    def register(
        self,
        type_: str,
        handler: JobHandler,
        on_failed: FailedHook | None = None,
        *,
        transactional: bool = True,
    ) -> None:
        self._specs[type_] = JobSpec(handler, on_failed, transactional)

    @property
    def job_types(self) -> list[str]:
        return sorted(self._specs)

    def set_notifier(self, notifier: Callable[[], None] | None) -> None:
        self._notifier = notifier

    def notify(self) -> None:
        if self._notifier is not None:
            self._notifier()

    # ---- producer ----

    def new_job_row(
        self,
        type_: str,
        payload: dict[str, Any],
        *,
        subject_id: str | None = None,
        delay_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Column values for a new queued job (ids are client-side UUIDv7)."""
        if type_ not in self._specs:
            raise ValueError(f"unknown job type {type_!r}")
        now = self._clock()
        return {
            "id": uuid7(),
            "type": type_,
            "subject_id": subject_id,
            "payload": payload,
            "status": JobStatus.QUEUED,
            "attempts": 0,
            "max_attempts": self._max_attempts,
            "run_after": now + timedelta(seconds=delay_seconds),
            "created_at": now,
            "updated_at": now,
        }

    def enqueue(
        self,
        session: Session,
        type_: str,
        payload: dict[str, Any],
        *,
        subject_id: str | None = None,
        delay_seconds: float = 0.0,
    ) -> Job:
        """Add a job to the caller's unit of work (it commits with the caller's transaction)."""
        job = Job(
            **self.new_job_row(type_, payload, subject_id=subject_id, delay_seconds=delay_seconds)
        )
        session.add(job)
        return job

    # ---- consumer ----

    def _claim(self, include_delayed: bool) -> ClaimedJob | None:
        """Atomically move the oldest due job queued -> running (one autocommit statement).

        Rows locked by another worker's in-flight claim are skipped, not waited on.
        """
        now = self._clock()
        due = select(Job.id).where(Job.status == JobStatus.QUEUED)
        if not include_delayed:
            due = due.where(Job.run_after <= now)
        next_job = (
            due.order_by(Job.run_after, Job.id)
            .limit(1)
            .with_for_update(skip_locked=True)
            .scalar_subquery()
        )
        with self._auto_sf() as session:
            row = session.execute(
                update(Job)
                .where(Job.id == next_job)
                .values(
                    status=JobStatus.RUNNING,
                    attempts=Job.attempts + 1,
                    started_at=now,
                    updated_at=now,
                )
                .returning(*_CLAIM_COLUMNS)
                .execution_options(synchronize_session=False)
            ).first()
            session.commit()  # no-op on autocommit; releases the SAVEPOINT in tests
        if row is None:
            return None
        return ClaimedJob(row.id, row.type, dict(row.payload), row.attempts, row.max_attempts,
                          row.subject_id)  # fmt: skip

    def _complete(self, ctx: JobContext, chain: bool) -> ClaimedJob | None:
        """One statement: handler writes + this job's done mark + follow-up jobs.

        With `chain`, the first follow-up is inserted already claimed and returned, so the caller
        runs it next without a claim round trip.
        """
        now = self._clock()
        done = (
            update(Job)
            .where(Job.id == ctx.job.id)
            .values(
                status=JobStatus.DONE,
                finished_at=now,
                last_error=None,
                updated_at=now,
                llm_usage=ctx.llm_usage,
            )
        )
        rows = [dict(r) for r in ctx.followups]
        nxt: ClaimedJob | None = None
        due = [r for r in rows if r["run_after"] <= now]  # delayed retries are never chained
        if chain and due:
            first = due[0]
            first.update(status=JobStatus.RUNNING, attempts=1, started_at=now)
            nxt = ClaimedJob(first["id"], first["type"], dict(first["payload"]), 1,
                             first["max_attempts"], first["subject_id"])  # fmt: skip
            # A multi-row INSERT needs the same keys in every row (e.g. a chained respond job
            # next to delayed delivery retries).
            for r in rows:
                r.setdefault("started_at", None)
        ctes = [stmt.cte(f"w{i}") for i, stmt in enumerate(ctx.writes)]
        main: Any
        if rows:
            main = insert(Job).values(rows).add_cte(done.cte("done"), *ctes)
        elif ctes:
            main = select(literal(1)).add_cte(done.cte("done"), *ctes)
        else:
            main = done
        ctx.session.execute(main)
        ctx.session.commit()
        return nxt

    def _execute(self, job: ClaimedJob, chain: bool) -> ClaimedJob | None:
        """Run one job; returns the chained follow-up to run next (if any)."""
        spec = self._specs.get(job.type)
        factory = self._sf if spec is None or spec.transactional else self._auto_sf
        t0 = time.perf_counter()
        with factory() as session:
            ctx = JobContext(session, job, self)
            try:
                if spec is None:
                    raise LookupError(f"no handler registered for job type {job.type!r}")
                with metering() as meter:  # every LLM call the handler makes is counted
                    spec.handler(ctx, dict(job.payload))
                ctx.llm_usage = meter.summary()
                if not spec.transactional and (session.new or session.dirty or session.deleted):
                    raise RuntimeError(
                        f"{job.type} is an autocommit job: write through ctx.write, not the ORM"
                    )
                nxt = self._complete(ctx, chain)
                log.info("job %s %s done (attempt %d, %.0f ms)", job.type, job.id, job.attempts,
                         (time.perf_counter() - t0) * 1000)  # fmt: skip
                if len(ctx.followups) > (0 if nxt is None else 1):
                    self.notify()  # follow-ups left in the queue for any worker
                return nxt
            except Exception as exc:  # any handler error -> retry or fail
                if spec is not None and spec.transactional:
                    session.rollback()
                # Autocommit jobs have nothing to roll back: their writes only run in the final
                # statement, which is atomic. (Rolling back would also undo a test's outer
                # transaction, which the autocommit session runs inside in tests.)
                error = f"{type(exc).__name__}: {exc}"
                log.warning(
                    "job %s %s attempt failed: %s", job.id, error, traceback.format_exc(limit=3)
                )
        self._record_failure(job, error)
        return None

    def _record_failure(self, job: ClaimedJob, error: str) -> None:
        """Re-queue with backoff, or fail permanently: one autocommit UPDATE (the claimed job
        already carries attempts / max_attempts). Only a permanent failure with an `on_failed`
        hook opens a transaction, for the hook's own writes."""
        now = self._clock()
        failed = job.attempts >= job.max_attempts
        values: dict[str, Any] = {"last_error": error[:1000], "updated_at": now}
        if failed:
            values.update(status=JobStatus.FAILED, finished_at=now)
        else:
            backoff = self._retry_base * 2 ** (job.attempts - 1)
            values.update(status=JobStatus.QUEUED, run_after=now + timedelta(seconds=backoff))
        with self._auto_sf() as session:
            session.execute(update(Job).where(Job.id == job.id).values(**values))
            session.commit()  # no-op on autocommit; releases the SAVEPOINT in tests
        if failed:
            log.error("job %s %s failed permanently: %s", job.type, job.id, error)
            spec = self._specs.get(job.type)
            if spec and spec.on_failed:
                with self._sf() as session:
                    try:
                        spec.on_failed(session, dict(job.payload), error)
                        session.commit()
                    except Exception:  # the hook must not mask the original failure
                        session.rollback()
                        log.exception("on_failed hook for %s raised", job.type)
        self.notify()

    def _run_claimed(self, job: ClaimedJob, budget: int) -> int:
        """Run a claimed job and its chained follow-ups (at most `budget` runs in total)."""
        runs = 0
        current: ClaimedJob | None = job
        while current is not None:
            runs += 1
            current = self._execute(current, chain=runs < min(budget, self._max_chain))
        return runs

    def run_one(self, *, include_delayed: bool = False) -> bool:
        """Claim one due job and run it (and its chain) in the calling thread."""
        return self._run_next(include_delayed, budget=self._max_chain) > 0

    def _run_next(self, include_delayed: bool, budget: int) -> int:
        job = self._claim(include_delayed)
        return 0 if job is None else self._run_claimed(job, budget)

    def run_until_idle(self, *, max_jobs: int = 1000, include_delayed: bool = True) -> int:
        """Test/script mode: run jobs synchronously until none remain (ignores backoff delays).

        Deterministic: one thread; each claimed job's chain runs to completion before the next
        claim (FIFO by run_after). Returns the number of job runs, chained ones included.
        """
        runs = 0
        while runs < max_jobs:
            n = self._run_next(include_delayed, budget=max_jobs - runs)
            if n == 0:
                return runs
            runs += n
        raise RuntimeError(f"run_until_idle stopped after {max_jobs} runs (job loop?)")

    def recover_stale(self) -> int:
        """Re-queue jobs a crashed process left `running`. Call before workers start.

        One autocommit statement: jobs that crashed on their last allowed attempt are failed
        instead of run again; the rest go back to `queued`.
        """
        crashed = "worker stopped while the job was running"
        now = self._clock()
        fail = (
            update(Job)
            .where(Job.status == JobStatus.RUNNING, Job.attempts >= Job.max_attempts)
            .values(status=JobStatus.FAILED, last_error=crashed, finished_at=now, updated_at=now)
            .returning(Job.id)
            .cte("fail")
        )
        requeue = (
            update(Job)
            .where(Job.status == JobStatus.RUNNING, Job.attempts < Job.max_attempts)
            .values(status=JobStatus.QUEUED, last_error=f"{crashed}; re-queued", updated_at=now)
            .returning(Job.id)
            .cte("requeue")
        )
        with self._auto_sf() as session:
            count = int(
                session.execute(
                    select(func.count()).select_from(requeue).add_cte(fail)
                ).scalar_one()
            )
            session.commit()
        if count:
            log.warning("re-queued %d jobs left running by a previous process", count)
        return count

    # ---- introspection ----

    def jobs_for(self, session: Session, subject_id: str) -> list[Job]:
        return list(
            session.scalars(
                select(Job).where(Job.subject_id == subject_id).order_by(Job.created_at, Job.id)
            )
        )

    def counts(self) -> dict[str, int]:
        with self._auto_sf() as session:
            rows = session.execute(select(Job.status, func.count()).group_by(Job.status)).all()
        return {status: int(n) for status, n in rows}
