"""Client-side token buckets: wait for capacity instead of failing, within a wait budget."""

from __future__ import annotations

import pytest

from app.llm.rate_limit import ModelLimiter, WaitBudgetExceeded, estimate_tokens, parse_duration


class FakeClock:
    """A clock that only moves when the limiter sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(clock: FakeClock, rpm: int = 30, tpm: int = 6000) -> ModelLimiter:
    return ModelLimiter(rpm=rpm, tpm=tpm, clock=clock, sleep=clock.sleep)


def test_calls_within_capacity_do_not_wait() -> None:
    clock = FakeClock()
    lim = limiter(clock)
    assert lim.acquire(2000, max_wait=60) == 0.0
    assert lim.acquire(2000, max_wait=60) == 0.0
    assert clock.sleeps == []


def test_waits_for_tokens_to_refill_instead_of_failing() -> None:
    clock = FakeClock()
    lim = limiter(clock, tpm=6000)  # 100 tokens/s
    lim.acquire(5000, max_wait=60)
    waited = lim.acquire(3000, max_wait=60)  # 1000 left, needs 2000 more -> 20 s
    assert waited == pytest.approx(20.0)
    assert sum(clock.sleeps) == pytest.approx(20.0)


def test_request_bucket_limits_bursts() -> None:
    clock = FakeClock()
    lim = limiter(clock, rpm=2, tpm=100_000)  # one request per 30 s
    lim.acquire(10, max_wait=60)
    lim.acquire(10, max_wait=60)
    assert lim.acquire(10, max_wait=60) == pytest.approx(30.0)


def test_wait_over_budget_raises_without_sleeping() -> None:
    clock = FakeClock()
    lim = limiter(clock, tpm=6000)
    lim.acquire(6000, max_wait=60)
    with pytest.raises(WaitBudgetExceeded) as err:
        lim.acquire(6000, max_wait=10)  # needs 60 s
    assert err.value.needed == pytest.approx(60.0) and clock.sleeps == []


def test_a_call_bigger_than_the_bucket_still_runs_once_full() -> None:
    clock = FakeClock()
    lim = limiter(clock, tpm=1000)
    assert lim.acquire(50_000, max_wait=60) == 0.0


def test_settle_refunds_an_overestimate_and_charges_an_underestimate() -> None:
    clock = FakeClock()
    lim = limiter(clock, tpm=6000)
    lim.acquire(3000, max_wait=60)
    lim.settle(estimated=3000, actual=1000)
    assert lim.tokens_available == pytest.approx(5000)
    lim.settle(estimated=1000, actual=2500)
    assert lim.tokens_available == pytest.approx(3500)


def test_headers_correct_the_bucket() -> None:
    clock = FakeClock()
    lim = limiter(clock, tpm=6000)
    lim.observe({"x-ratelimit-remaining-tokens": "500"})
    assert lim.tokens_available == pytest.approx(500)
    lim.observe({"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "7.5s"})
    assert lim.acquire(10, max_wait=60) == pytest.approx(7.5)


def test_penalize_blocks_everyone_for_retry_after() -> None:
    clock = FakeClock()
    lim = limiter(clock)
    lim.penalize(4.0)
    assert lim.acquire(10, max_wait=60) == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [("7.66s", 7.66), ("2m59.56s", 179.56), ("1h2m", 3720.0), ("120ms", 0.12), ("3", 3.0),
     ("", None), (None, None), ("soon", None)],
)  # fmt: skip
def test_parse_duration(raw: str | None, seconds: float | None) -> None:
    got = parse_duration(raw)
    assert got == (pytest.approx(seconds) if seconds is not None else None)


def test_estimate_is_chars_over_four_plus_output() -> None:
    assert estimate_tokens(4000, 300) == 1300
