from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel

from app.llm.base import LLMError, LLMRequest, LLMTier
from app.llm.factory import build_llm
from app.llm.groq_client import LLMRateLimited, LLMSchemaError
from app.llm.offline_fallback import OfflineFallbackLLM, is_daily_quota
from tests.helpers import make_settings

DAILY = LLMRateLimited(
    "groq rate limited (429) after retries: Rate limit reached for model `openai/gpt-oss-20b` "
    "on tokens per day (TPD): Limit 200000, Used 199545"
)
MINUTE = LLMRateLimited("groq rate limited (429) after retries: on tokens per minute (TPM)")


class Out(BaseModel):
    who: str


class Fake:
    """A provider that answers, or raises the queued errors in order."""

    def __init__(self, name: str, errors: list[Exception] | None = None) -> None:
        self.name, self.errors, self.calls = name, list(errors or []), 0

    @property
    def provider(self) -> str:
        return self.name

    def model_for(self, tier: LLMTier) -> str:
        return f"{self.name}-{tier.value}"

    def complete(self, request: LLMRequest[Out]) -> Out:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return Out(who=self.name)


REQ = LLMRequest(task="t", schema=Out, system="s", user="u")


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 13, 15, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def test_daily_quota_switches_to_mock_until_utc_midnight() -> None:
    clock, groq, mock = Clock(), Fake("groq", [DAILY]), Fake("mock")
    llm = OfflineFallbackLLM(groq, mock, clock=clock)
    assert llm.complete(REQ).who == "mock"  # the tripping call is answered offline
    s = llm.status()
    assert (s.mode, s.provider, s.reason) == ("offline", "mock", "LLM daily quota reached")
    assert s.until == datetime(2026, 12, 14, tzinfo=UTC)
    assert llm.complete(REQ).who == "mock" and groq.calls == 1  # Groq not called again
    clock.now = datetime(2026, 12, 14, 0, 0, 1, tzinfo=UTC)
    assert llm.complete(REQ).who == "groq"
    assert llm.status().mode == "llm"


def test_other_failures_go_offline_only_after_the_threshold() -> None:
    groq, mock = Fake("groq", [MINUTE, LLMError("groq timeout"), MINUTE]), Fake("mock")
    llm = OfflineFallbackLLM(groq, mock, failures_before_offline=3, clock=Clock())
    for _ in range(2):
        with pytest.raises(LLMError):  # callers keep their per-step fallback
            llm.complete(REQ)
    assert llm.status().mode == "llm"
    assert llm.complete(REQ).who == "mock"
    assert llm.status().reason == "3 LLM failures in a row"


def test_a_success_resets_the_failure_count_and_schema_errors_dont_count() -> None:
    errors: list[Exception] = [MINUTE, MINUTE, LLMSchemaError("bad json")]
    groq = Fake("groq", errors)
    llm = OfflineFallbackLLM(groq, Fake("mock"), failures_before_offline=3, clock=Clock())
    for _ in range(3):
        with pytest.raises(LLMError):
            llm.complete(REQ)
    assert llm.status().mode == "llm"  # 2 failures + a schema error: still online
    assert llm.complete(REQ).who == "groq"


def test_no_primary_runs_offline_with_a_reason() -> None:
    llm = OfflineFallbackLLM(None, Fake("mock"), clock=Clock())
    assert llm.complete(REQ).who == "mock"
    assert llm.status().reason == "no LLM API key configured"
    assert llm.model_for(LLMTier.FAST) == "mock-fast"


def test_is_daily_quota() -> None:
    assert is_daily_quota(DAILY)
    assert not is_daily_quota(MINUTE)
    assert not is_daily_quota(LLMError("groq HTTP 500: per day maintenance"))  # not a 429


def test_factory_wraps_in_demo_and_starts_offline_without_a_key() -> None:
    llm = build_llm(make_settings(app_env="demo", llm_provider="groq", groq_api_key=None))
    assert isinstance(llm, OfflineFallbackLLM)
    assert llm.status().mode == "offline"
    assert not isinstance(build_llm(make_settings(llm_provider="mock")), OfflineFallbackLLM)


def test_midnight_is_computed_in_utc() -> None:
    clock = Clock()
    clock.now = datetime(2026, 12, 13, 23, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    llm = OfflineFallbackLLM(Fake("groq", [DAILY]), Fake("mock"), clock=clock)
    llm.complete(REQ)
    assert llm.status().until == datetime(2026, 12, 14, tzinfo=UTC)
