"""Per-endpoint circuit breaker for webhook delivery (pure logic; state lives in Postgres).

closed --(N consecutive failures)--> open --(after `open_seconds`)--> half-open: ONE trial request
  trial succeeds -> closed (failures reset); trial fails -> open again (timer restarts).

While a circuit is open, its notifications stay `queued` (so they show as pending in the inbox)
and are re-scheduled for when the circuit can be tried again. A deferred notification uses up no
delivery attempt, so an outage doesn't burn through the retry budget and dead-letter work an
inbox poll or a later push could still deliver.

The state is read in the delivery job's one read and written in its one combined write (no
extra round trips). Two delivery jobs for the same endpoint running at the same moment can both
see "open, timer elapsed" and each send one trial; the cost is one extra request, so there is no
lease.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"  # transient: reported while a trial runs; persisted as open/closed


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 5
    open_seconds: float = 60.0


@dataclass(frozen=True)
class Circuit:
    endpoint: str
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: datetime | None = None


@dataclass(frozen=True)
class Admission:
    """Which of an endpoint's notifications to send now; the rest wait until `retry_at`."""

    send: int  # how many to send (the first `send` of the endpoint's batch)
    trial: bool  # a half-open trial: exactly one request
    retry_at: datetime | None  # for the deferred ones


def admit(circuit: Circuit | None, pending: int, now: datetime, cfg: BreakerConfig) -> Admission:
    if circuit is None or circuit.state is CircuitState.CLOSED:
        return Admission(send=pending, trial=False, retry_at=None)
    reopen_at = (circuit.opened_at or now) + timedelta(seconds=cfg.open_seconds)
    if now < reopen_at:
        return Admission(send=0, trial=False, retry_at=reopen_at)
    # timer elapsed: half-open, one trial request; the others wait for its result
    return Admission(send=min(1, pending), trial=True, retry_at=now)


def record(
    circuit: Circuit | None,
    endpoint: str,
    results: Sequence[bool],
    trial: bool,
    now: datetime,
    cfg: BreakerConfig,
) -> Circuit:
    """The circuit after this batch's results (in send order) for one endpoint."""
    c = circuit or Circuit(endpoint)
    if not results:
        return c
    if trial:
        if results[0]:
            return Circuit(endpoint)  # closed, failures reset
        return replace(
            c, state=CircuitState.OPEN, opened_at=now,
            consecutive_failures=c.consecutive_failures + 1,
        )  # fmt: skip
    failures = c.consecutive_failures
    for ok in results:
        failures = 0 if ok else failures + 1
    if failures >= cfg.failure_threshold:
        return replace(c, state=CircuitState.OPEN, opened_at=now, consecutive_failures=failures)
    return Circuit(endpoint, consecutive_failures=failures)


def deferred_delay(admission: Admission, trial_ok: bool | None, now: datetime,
                   cfg: BreakerConfig) -> float:  # fmt: skip
    """Seconds until the deferred notifications are tried again."""
    if admission.trial:
        # the trial decided: closed -> send the rest promptly; failed -> wait a full open period
        return 1.0 if trial_ok else cfg.open_seconds
    assert admission.retry_at is not None
    return max(1.0, (admission.retry_at - now).total_seconds())
