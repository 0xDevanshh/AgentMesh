"""Groq provider: OpenAI-compatible chat completions over httpx (no SDK).

- Strict structured output: `response_format = {"type": "json_schema", "json_schema": {name,
  strict: true, schema}}` with the schema from `strict_schema.to_strict_schema`; the reply is
  parsed, `prune_nulls`-ed and validated with the request's Pydantic model.
- Tiers map to models (`GROQ_MODEL_FAST` / `GROQ_MODEL_QUALITY`); gpt-oss are reasoning models,
  so each tier sends a `reasoning_effort` (fast: low, quality: medium) unless set to "".
- Rate limits: before sending, each call WAITS for capacity in its model's token bucket
  (requests/min + tokens/min, app/llm/rate_limit.py), corrected by Groq's x-ratelimit-*
  headers. A 429 is still retried (at most `llm_max_retries` times) after its Retry-After. The
  total wait per call is capped (`llm_rate_limit_max_wait_seconds`); beyond it the call fails
  with LLMRateLimited and the caller falls back. A semaphore caps in-flight calls per process.
- 20 s request timeout. No streaming, no tools.
- Every call is logged (task, tier, model, latency, tokens, outcome) and recorded in the current
  job's usage meter (app/llm/usage.py). Any failure raises LLMError; callers fall back
  deterministically (rules enricher, judge midpoint rule, responder skip).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from app.llm.base import LLMError, LLMRefusal, LLMRequest, LLMTier, T
from app.llm.rate_limit import ModelLimiter, WaitBudgetExceeded, estimate_tokens
from app.llm.strict_schema import prune_nulls, to_strict_schema
from app.llm.usage import CallRecord, record

log = logging.getLogger(__name__)

_MAX_RETRY_WAIT = 30.0


class LLMSchemaError(LLMError):
    """The model's output didn't match the schema (Groq 400 json_validate_failed, or Pydantic)."""


class LLMRateLimited(LLMError):
    pass


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    raw = resp.headers.get("retry-after")
    if raw:
        try:
            return min(_MAX_RETRY_WAIT, max(0.0, float(raw)))
        except ValueError:
            try:
                return min(_MAX_RETRY_WAIT, max(0.0, parsedate_to_datetime(raw).timestamp()
                                                - time.time()))  # fmt: skip
            except (TypeError, ValueError):
                pass
    return float(2**attempt)  # 1 s, 2 s, ...


class GroqLLM:
    def __init__(
        self,
        *,
        api_key: SecretStr,
        model_fast: str,
        model_quality: str,
        base_url: str = "https://api.groq.com/openai/v1",
        reasoning_effort_fast: str = "low",
        reasoning_effort_quality: str = "medium",
        min_completion_tokens: int = 2048,
        prices: dict[LLMTier, tuple[float, float]] | None = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        max_concurrency: int = 4,
        limits: dict[LLMTier, tuple[int, int]] | None = None,  # tier -> (rpm, tpm)
        max_wait_seconds: float = 60.0,
        estimate_margins: dict[LLMTier, float] | None = None,  # tier -> +fraction
        temperature: float | None = None,  # None: the provider default (the eval sends 0)
        transport: httpx.BaseTransport | None = None,
        sleep: Any = time.sleep,
        clock: Any = time.monotonic,
    ) -> None:
        if not api_key.get_secret_value():
            raise LLMError("GROQ_API_KEY is not set")
        self._models = {LLMTier.FAST: model_fast, LLMTier.QUALITY: model_quality}
        self._margins = dict(estimate_margins or {})
        self._effort = {LLMTier.FAST: reasoning_effort_fast,
                        LLMTier.QUALITY: reasoning_effort_quality}  # fmt: skip
        self._min_tokens = min_completion_tokens
        self._temperature = temperature
        self._prices = prices or {}
        self._max_retries = max_retries
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._sleep = sleep
        self._max_wait = max_wait_seconds
        # One limiter per MODEL (two tiers on the same model share its quota).
        by_model: dict[str, ModelLimiter] = {}
        self._limiters: dict[LLMTier, ModelLimiter] = {}
        for tier, model in self._models.items():
            rpm, tpm = (limits or {}).get(tier, (1_000_000, 1_000_000_000))
            if model not in by_model:
                by_model[model] = ModelLimiter(rpm=rpm, tpm=tpm, clock=clock, sleep=sleep)
            self._limiters[tier] = by_model[model]
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
        )

    @property
    def provider(self) -> str:
        return "groq"

    def model_for(self, tier: LLMTier) -> str:
        return self._models[tier]

    def body(self, request: LLMRequest[T]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model_for(request.tier),
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": request.task,
                    "strict": True,
                    "schema": to_strict_schema(request.schema),
                },
            },
            "max_completion_tokens": max(request.max_tokens, self._min_tokens),
            "stream": False,
        }
        if self._effort[request.tier]:
            body["reasoning_effort"] = self._effort[request.tier]
        if self._temperature is not None:
            body["temperature"] = self._temperature
        return body

    def complete(self, request: LLMRequest[T]) -> T:
        t0 = time.perf_counter()
        usage: dict[str, Any] = {}
        outcome = "ok"
        waits = [0.0]
        limiter = self._limiters[request.tier]
        estimate = estimate_tokens(len(request.system) + len(request.user), request.max_tokens)
        # Groq counts more than our chars/4 estimate on long prompts (reasoning, tokenizer):
        # a safety margin keeps the bucket from letting a call through that the provider 429s.
        estimate = int(estimate * (1 + self._margins.get(request.tier, 0.0)))
        try:
            try:
                waits[0] += limiter.acquire(estimate, self._max_wait)
            except WaitBudgetExceeded as exc:
                waits[0] += exc.waited
                raise LLMRateLimited(f"groq: {exc} (wait budget {self._max_wait:.0f} s)") from exc
            with self._slots:
                data = self._post(self.body(request), limiter, waits)
            usage = data.get("usage") or {}
            actual = usage.get("total_tokens") or (
                int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
            )
            limiter.settle(estimate, int(actual))
            return self._parse(request, data)
        except LLMSchemaError:
            outcome = "schema_error"
            raise
        except LLMRateLimited:
            outcome = "rate_limited"
            raise
        except LLMRefusal:
            outcome = "refused"
            raise
        except httpx.TimeoutException as exc:
            outcome = "timeout"
            raise LLMError(f"groq timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            outcome = "http_error"
            raise LLMError(f"groq transport error: {type(exc).__name__}") from exc
        except LLMError:
            outcome = "http_error"
            raise
        finally:
            self._log(request, t0, usage, outcome, waits[0])

    def _post(
        self, body: dict[str, Any], limiter: ModelLimiter, waits: list[float]
    ) -> dict[str, Any]:
        for attempt in range(self._max_retries + 1):
            resp = self._http.post("/chat/completions", json=body)
            limiter.observe(resp.headers)
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if retryable and attempt < self._max_retries:
                wait = _retry_after(resp, attempt)
                if resp.status_code == 429:
                    if waits[0] + wait > self._max_wait:
                        raise LLMRateLimited(
                            f"groq rate limited (429); Retry-After {wait:.0f} s exceeds the wait "
                            f"budget: {_error_message(resp)}"
                        )
                    limiter.penalize(wait)  # other threads hold off too
                log.info("groq %s, retry %d in %.1f s: %s", resp.status_code, attempt + 1, wait,
                         _error_message(resp)[:200])  # fmt: skip
                self._sleep(wait)
                waits[0] += wait
                continue
            if resp.status_code == 429:
                raise LLMRateLimited(
                    f"groq rate limited (429) after retries: {_error_message(resp)}"
                )
            if resp.status_code == 400 and "json_validate_failed" in resp.text:
                raise LLMSchemaError("groq: model output failed the JSON schema")
            if resp.status_code >= 400:
                raise LLMError(f"groq HTTP {resp.status_code}: {_error_message(resp)}")
            data: dict[str, Any] = resp.json()
            return data
        raise LLMError("unreachable")  # pragma: no cover

    @staticmethod
    def _parse(request: LLMRequest[T], data: dict[str, Any]) -> T:
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("groq: malformed response") from exc
        if message.get("refusal"):
            raise LLMRefusal("groq: model refused")
        if choice.get("finish_reason") == "length":
            raise LLMError("groq: output truncated (finish_reason=length)")
        try:
            parsed = json.loads(message.get("content") or "")
            return request.schema.model_validate(prune_nulls(request.schema, parsed))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMSchemaError(f"groq output failed validation: {exc}") from exc

    def _log(
        self,
        request: LLMRequest[Any],
        t0: float,
        usage: dict[str, Any],
        outcome: str,
        wait_s: float = 0.0,
    ) -> None:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        price_in, price_out = self._prices.get(request.tier, (0.0, 0.0))
        rec = CallRecord(
            task=request.task,
            tier=request.tier.value,
            model=self.model_for(request.tier),
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=(prompt * price_in + completion * price_out) / 1_000_000,
            outcome=outcome,
            wait_ms=wait_s * 1000,
        )
        record(rec)
        log.info("llm call task=%s tier=%s model=%s latency_ms=%.0f wait_ms=%.0f prompt_tokens=%d "
                 "completion_tokens=%d cost_usd=%.6f outcome=%s", rec.task, rec.tier, rec.model,
                 rec.latency_ms, rec.wait_ms, prompt, completion, rec.cost_usd,
                 outcome)  # fmt: skip


def _error_message(resp: httpx.Response) -> str:
    """The API's error message only (never request headers, so never the key)."""
    try:
        return str(resp.json().get("error", {}).get("message", ""))[:300]
    except ValueError:
        return resp.text[:300]
