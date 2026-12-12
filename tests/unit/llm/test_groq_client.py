"""GroqLLM over a fake transport: request shape, parsing, retries, errors, usage metering."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.llm.base import LLMError, LLMRequest, LLMTier
from app.llm.groq_client import GroqLLM, LLMRateLimited, LLMSchemaError
from app.llm.usage import metering
from app.routing.judge import JudgeVerdict

OK = {"relevant": True, "confidence": 0.8, "reason": "tie-in", "suggested_angle": None}


def reply(content: Any, status: int = 200, headers: dict[str, str] | None = None,
          finish: str = "stop") -> httpx.Response:  # fmt: skip
    body = {
        "choices": [{"message": {"role": "assistant", "content": json.dumps(content)},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }  # fmt: skip
    return httpx.Response(status, json=body, headers=headers)


class Fake:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)


def client(fake: Fake, sleeps: list[float] | None = None, **kw: Any) -> GroqLLM:
    return GroqLLM(
        api_key=SecretStr("gsk-test"),
        model_fast="fast-m",
        model_quality="quality-m",
        transport=httpx.MockTransport(fake),
        prices={LLMTier.FAST: (0.17, 0.36), LLMTier.QUALITY: (0.33, 0.71)},
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
        **kw,
    )


def req(tier: LLMTier = LLMTier.FAST) -> LLMRequest[JudgeVerdict]:
    return LLMRequest(task="judge_relevance", schema=JudgeVerdict, system="sys", user="usr",
                      tier=tier, max_tokens=300)  # fmt: skip


def test_request_shape_strict_schema_tier_model_and_reasoning_effort() -> None:
    fake = Fake(reply(OK), reply(OK))
    llm = client(fake)
    out = llm.complete(req())
    assert out.relevant and out.suggested_angle == ""  # null pruned -> default
    body = json.loads(fake.requests[0].content)
    assert body["model"] == "fast-m" and body["reasoning_effort"] == "low"
    assert body["response_format"]["type"] == "json_schema"
    js = body["response_format"]["json_schema"]
    assert js["strict"] is True and js["name"] == "judge_relevance"
    assert js["schema"]["additionalProperties"] is False
    assert body["max_completion_tokens"] == 2048  # reasoning tokens need room
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert "tools" not in body and body["stream"] is False
    assert fake.requests[0].headers["authorization"] == "Bearer gsk-test"
    llm.complete(req(LLMTier.QUALITY))
    quality = json.loads(fake.requests[1].content)
    assert quality["model"] == "quality-m" and quality["reasoning_effort"] == "medium"


def test_empty_effort_is_not_sent() -> None:
    fake = Fake(reply(OK))
    client(fake, reasoning_effort_fast="").complete(req())
    assert "reasoning_effort" not in json.loads(fake.requests[0].content)


def test_retries_429_and_5xx_honoring_retry_after() -> None:
    sleeps: list[float] = []
    fake = Fake(httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(503), reply(OK))
    assert client(fake, sleeps).complete(req()).relevant
    assert sleeps == [3.0, 2.0]  # Retry-After, then backoff 2**1
    assert len(fake.requests) == 3


def test_gives_up_after_two_retries() -> None:
    fake = Fake(*(httpx.Response(429) for _ in range(3)))
    with pytest.raises(LLMRateLimited):
        client(fake).complete(req())
    assert len(fake.requests) == 3


def test_schema_failures_raise_schema_error_without_retry() -> None:
    bad = httpx.Response(400, json={"error": {"message": "json_validate_failed: ...",
                                              "code": "json_validate_failed"}})  # fmt: skip
    fake = Fake(bad)
    with pytest.raises(LLMSchemaError):
        client(fake).complete(req())
    assert len(fake.requests) == 1
    with pytest.raises(LLMSchemaError):
        client(Fake(reply({"relevant": "maybe"}))).complete(req())


def test_truncation_and_other_errors_raise_llm_error() -> None:
    with pytest.raises(LLMError, match="truncated"):
        client(Fake(reply(OK, finish="length"))).complete(req())
    with pytest.raises(LLMError, match="401"):
        client(Fake(httpx.Response(401, json={"error": {"message": "Invalid API Key"}}))).complete(
            req()
        )


def test_calls_are_metered_with_tokens_and_cost() -> None:
    with metering() as meter:
        client(Fake(reply(OK))).complete(req())
        with pytest.raises(LLMError):
            client(Fake(httpx.Response(429), httpx.Response(429), httpx.Response(429))).complete(
                req()
            )
    summary = meter.summary()
    assert summary is not None
    assert summary["calls"] == 2 and summary["prompt_tokens"] == 1000
    assert summary["outcomes"] == {"ok": 1, "rate_limited": 1}
    assert summary["cost_usd"] == pytest.approx((1000 * 0.17 + 200 * 0.36) / 1e6)


def test_key_never_in_error_messages() -> None:
    fake = Fake(httpx.Response(500, text="boom"), httpx.Response(500), httpx.Response(500))
    with pytest.raises(LLMError) as exc:
        client(fake).complete(req())
    assert "gsk-test" not in str(exc.value)


# ---------- client-side rate limiting ----------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limited(fake: Fake, clock: Clock, tpm: int, max_wait: float = 60.0) -> GroqLLM:
    return GroqLLM(
        api_key=SecretStr("gsk-test"),
        model_fast="fast-m",
        model_quality="quality-m",
        transport=httpx.MockTransport(fake),
        limits={LLMTier.FAST: (30, tpm), LLMTier.QUALITY: (30, tpm)},
        max_wait_seconds=max_wait,
        sleep=clock.sleep,
        clock=clock,
    )


def test_second_call_waits_for_token_capacity_instead_of_failing() -> None:
    clock = Clock()
    fake = Fake(reply(OK), reply(OK))  # usage: 1200 tokens per call
    llm = limited(fake, clock, tpm=1500)  # 25 tokens/s
    with metering() as m:
        llm.complete(req())
        llm.complete(req())  # 300 left, needs ~301 (estimate) -> waits ~12 s
    assert len(fake.requests) == 2 and sum(clock.sleeps) > 0
    assert m.summary()["rate_limit_wait_ms"] == pytest.approx(sum(clock.sleeps) * 1000)
    assert not m.summary()["fallbacks"]


def test_wait_over_budget_is_a_rate_limit_error_without_a_request() -> None:
    clock = Clock()
    fake = Fake(reply(OK))
    llm = limited(fake, clock, tpm=1300, max_wait=5.0)  # ~21.7 tokens/s
    llm.complete(req())  # leaves 100 tokens; the next call needs ~9 s
    with pytest.raises(LLMRateLimited, match="wait budget"):
        llm.complete(req())
    assert len(fake.requests) == 1 and clock.sleeps == []


def test_429_whose_retry_after_exceeds_the_budget_is_not_slept_on() -> None:
    clock = Clock()
    fake = Fake(reply({}, 429, {"retry-after": "20"}))
    with pytest.raises(LLMRateLimited, match="exceeds the wait budget"):
        limited(fake, clock, tpm=100_000, max_wait=10.0).complete(req())
    assert clock.sleeps == []


def test_tiers_on_the_same_model_share_one_bucket() -> None:
    clock = Clock()
    fake = Fake(reply(OK), reply(OK))
    llm = GroqLLM(
        api_key=SecretStr("gsk-test"), model_fast="same", model_quality="same",
        transport=httpx.MockTransport(fake), limits={LLMTier.FAST: (30, 1500),
        LLMTier.QUALITY: (30, 1500)}, sleep=clock.sleep, clock=clock,
    )  # fmt: skip
    llm.complete(req(LLMTier.FAST))
    llm.complete(req(LLMTier.QUALITY))
    assert sum(clock.sleeps) > 0


def test_quality_estimates_carry_a_safety_margin() -> None:
    clock = Clock()
    fake = Fake(reply(OK))
    llm = GroqLLM(
        api_key=SecretStr("gsk-test"), model_fast="f", model_quality="q",
        transport=httpx.MockTransport(fake), limits={LLMTier.FAST: (30, 1000),
        LLMTier.QUALITY: (30, 1000)}, estimate_margins={LLMTier.QUALITY: 0.15},
        sleep=clock.sleep, clock=clock,
    )  # fmt: skip
    # Estimate 301 tokens -> 346 with +15%; 1000 - 346 left before settle.
    limiter = llm._limiters[LLMTier.QUALITY]
    before = limiter.tokens_available
    fake.responses = [httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
        "content": json.dumps(OK)}, "finish_reason": "stop"}]})]  # fmt: skip
    llm.complete(req(LLMTier.QUALITY))  # no usage reported: the estimate stays charged
    assert before - limiter.tokens_available == pytest.approx(346, abs=1)
