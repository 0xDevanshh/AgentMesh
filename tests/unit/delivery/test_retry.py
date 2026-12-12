"""Retry policy: schedule with jitter, Retry-After, give-up rules."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from app.delivery.retry import BASE_SCHEDULE, RetryPolicy, is_retryable, parse_retry_after

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def test_schedule_grows_from_10s_to_6h_within_jitter() -> None:
    policy = RetryPolicy(rng=random.Random(7))
    assert BASE_SCHEDULE == (10, 60, 600, 3600, 21600)
    for attempt, base in enumerate(BASE_SCHEDULE, start=1):
        delays = [policy.delay_after(attempt) for _ in range(50)]
        assert all(0.8 * base <= d <= 1.2 * base for d in delays)
        assert len(set(delays)) > 1  # jittered, not constant


def test_retry_after_replaces_backoff() -> None:
    assert RetryPolicy().delay_after(1, retry_after=120.0) == 120.0


@pytest.mark.parametrize(
    ("header", "expected"),
    [("120", 120.0), ("0", 1.0), ("999999", 6 * 3600.0), (None, None), ("soon", None)],
)
def test_parse_retry_after_seconds(header: str | None, expected: float | None) -> None:
    assert parse_retry_after(header, NOW) == expected


def test_parse_retry_after_http_date() -> None:
    header = format_datetime(NOW + timedelta(minutes=5), usegmt=True)
    assert parse_retry_after(header, NOW) == pytest.approx(300.0)


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (None, True),
        (500, True),
        (503, True),
        (408, True),
        (429, True),
        (400, False),
        (401, False),
        (404, False),
        (410, False),
    ],
)
def test_retryable_statuses(status: int | None, retryable: bool) -> None:
    assert is_retryable(status) is retryable


def test_gives_up_after_max_attempts_or_on_4xx() -> None:
    p = RetryPolicy(max_attempts=6)
    assert not p.gives_up(5, 503)
    assert p.gives_up(6, 503)
    assert p.gives_up(1, 404)
