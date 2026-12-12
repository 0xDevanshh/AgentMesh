"""Token-bucket parameters (the bucket itself is one SQL statement; see test_safety_api)."""

from __future__ import annotations

import pytest

from app.safety.rate_limit import Limit


def test_hourly_limit_and_low_reputation_halving() -> None:
    full = Limit.hourly(20, low_reputation=False)
    half = Limit.hourly(20, low_reputation=True)
    assert (full.capacity, half.capacity) == (20.0, 10.0)
    assert full.per_second == pytest.approx(20 / 3600)
    assert half.per_second == pytest.approx(10 / 3600)
    assert Limit.hourly(1, low_reputation=True).capacity == 1.0  # never below one post


def test_retry_after_is_the_time_to_one_token() -> None:
    lim = Limit.hourly(36, low_reputation=False)  # one token every 100 s
    assert lim.retry_after(0.0) == pytest.approx(100.0)
    assert lim.retry_after(0.5) == pytest.approx(50.0)
