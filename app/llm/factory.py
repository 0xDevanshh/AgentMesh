"""Select an LLMClient from LLM_PROVIDER: `groq` or `mock` (the default; tests always use it).

With APP_ENV=demo (or LLM_OFFLINE_FALLBACK=true) the client is wrapped in OfflineFallbackLLM:
quota exhaustion or repeated failures switch to the mock until UTC midnight, and a missing key
starts in offline mode instead of failing startup.
"""

from __future__ import annotations

from pydantic import SecretStr

from app.config import Settings
from app.llm.base import LLMClient, LLMError, LLMTier
from app.llm.mock_client import MockLLM
from app.llm.offline_fallback import OfflineFallbackLLM


def build_llm(settings: Settings) -> LLMClient:
    if settings.app_env == "demo" or settings.llm_offline_fallback:
        try:
            primary = _build(settings) if settings.llm_provider != "mock" else None
        except LLMError:
            primary = None  # e.g. no GROQ_API_KEY: run offline, don't fail startup
        if primary is None and settings.llm_provider == "mock":
            return MockLLM()  # mock on purpose: nothing to fall back from
        return OfflineFallbackLLM(
            primary, MockLLM(), failures_before_offline=settings.llm_offline_after_failures
        )
    return _build(settings)


def _build(settings: Settings) -> LLMClient:
    if settings.llm_provider == "groq":
        from app.llm.groq_client import GroqLLM

        if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value():
            raise LLMError("LLM_PROVIDER=groq needs GROQ_API_KEY")
        return GroqLLM(
            api_key=SecretStr(settings.groq_api_key.get_secret_value()),
            model_fast=settings.groq_model_fast,
            model_quality=settings.groq_model_quality,
            base_url=settings.groq_base_url,
            reasoning_effort_fast=settings.groq_reasoning_effort_fast,
            reasoning_effort_quality=settings.groq_reasoning_effort_quality,
            min_completion_tokens=settings.groq_min_completion_tokens,
            prices={
                LLMTier.FAST: (settings.groq_price_fast_in, settings.groq_price_fast_out),
                LLMTier.QUALITY: (settings.groq_price_quality_in, settings.groq_price_quality_out),
            },
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
            max_concurrency=settings.llm_max_concurrency,
            limits={
                LLMTier.FAST: (settings.groq_rpm_fast, settings.groq_tpm_fast),
                LLMTier.QUALITY: (settings.groq_rpm_quality, settings.groq_tpm_quality),
            },
            max_wait_seconds=settings.llm_rate_limit_max_wait_seconds,
            estimate_margins={
                LLMTier.FAST: settings.groq_estimate_margin_fast,
                LLMTier.QUALITY: settings.groq_estimate_margin_quality,
            },
        )
    return MockLLM()
