from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.services.demo_limits import DemoLimitError, DemoPostLimiter


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def test_per_ip_cap_with_retry_after_and_sliding_window() -> None:
    clock = Clock()
    lim = DemoPostLimiter(per_hour=20, per_ip_per_hour=2, clock=clock)
    lim.check_and_record("1.1.1.1")
    clock.now += timedelta(minutes=10)
    lim.check_and_record("1.1.1.1")
    with pytest.raises(DemoLimitError) as exc:
        lim.check_and_record("1.1.1.1")
    assert exc.value.scope == "ip" and exc.value.retry_after == 50 * 60
    assert "2 posts per hour for your network" in str(exc.value)
    lim.check_and_record("2.2.2.2")  # another visitor is unaffected
    clock.now += timedelta(minutes=50)  # the first post leaves the window
    lim.check_and_record("1.1.1.1")


def test_global_cap_across_visitors() -> None:
    clock = Clock()
    lim = DemoPostLimiter(per_hour=3, per_ip_per_hour=5, clock=clock)
    for ip in ("a", "b", "c"):
        lim.check_and_record(ip)
    with pytest.raises(DemoLimitError) as exc:
        lim.check_and_record("d")
    assert exc.value.scope == "global"
    assert lim.usage() == (3, 3)
    lim.reset()
    assert lim.usage() == (0, 3)
    lim.check_and_record("d")


def test_rejected_attempt_is_not_counted() -> None:
    lim = DemoPostLimiter(per_hour=2, per_ip_per_hour=1, clock=Clock())
    lim.check_and_record("a")
    with pytest.raises(DemoLimitError):
        lim.check_and_record("a")
    assert lim.usage() == (1, 2)  # the refused attempt didn't use global capacity
