"""Circuit-breaker state transitions (pure; no DB)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.delivery.circuit_breaker import (
    BreakerConfig,
    Circuit,
    CircuitState,
    admit,
    deferred_delay,
    record,
)

URL = "https://hooks.example/asama"
T0 = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
CFG = BreakerConfig(failure_threshold=5, open_seconds=60)


def test_closed_sends_everything() -> None:
    adm = admit(None, 3, T0, CFG)
    assert (adm.send, adm.trial, adm.retry_at) == (3, False, None)


def test_opens_after_five_consecutive_failures() -> None:
    c = record(None, URL, [False] * 4, False, T0, CFG)
    assert c.state is CircuitState.CLOSED and c.consecutive_failures == 4
    c = record(c, URL, [False], False, T0, CFG)
    assert c.state is CircuitState.OPEN and c.opened_at == T0


def test_a_success_resets_the_count() -> None:
    c = record(None, URL, [False, False, False, False, True, False], False, T0, CFG)
    assert c.state is CircuitState.CLOSED and c.consecutive_failures == 1


def test_open_defers_until_the_timer_then_allows_one_trial() -> None:
    c = Circuit(URL, CircuitState.OPEN, 5, T0)
    early = admit(c, 4, T0 + timedelta(seconds=30), CFG)
    assert early.send == 0 and early.retry_at == T0 + timedelta(seconds=60)
    assert deferred_delay(early, None, T0 + timedelta(seconds=30), CFG) == 30
    later = admit(c, 4, T0 + timedelta(seconds=61), CFG)
    assert later.send == 1 and later.trial


def test_trial_success_closes_failure_reopens() -> None:
    c = Circuit(URL, CircuitState.OPEN, 5, T0)
    t1 = T0 + timedelta(seconds=61)
    assert record(c, URL, [True], True, t1, CFG) == Circuit(URL)
    again = record(c, URL, [False], True, t1, CFG)
    assert again.state is CircuitState.OPEN and again.opened_at == t1
    trial = admit(c, 3, t1, CFG)
    assert deferred_delay(trial, True, t1, CFG) == 1.0  # closed: send the rest promptly
    assert deferred_delay(trial, False, t1, CFG) == 60  # failed: a full open period
