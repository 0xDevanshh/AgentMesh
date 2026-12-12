"""Select an LLMClient from LLM_PROVIDER."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.mock_client import MockLLM


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "anthropic":
        from app.llm.anthropic_client import AnthropicLLM

        return AnthropicLLM(
            model_fast=settings.anthropic_model_fast,
            model_quality=settings.anthropic_model_quality,
            api_key=settings.anthropic_api_key or None,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "openai":
        from app.llm.openai_client import OpenAILLM

        return OpenAILLM(
            model_fast=settings.openai_model_fast,
            model_quality=settings.openai_model_quality,
            api_key=settings.openai_api_key or None,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockLLM()
