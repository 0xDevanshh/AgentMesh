"""Anthropic provider (official SDK, structured outputs, refusal handling). Lazy import.

- Structured output via `messages.parse(output_format=<Pydantic model>)`; no forced tool_choice,
  no assistant prefill (both rejected on current models).
- Fast tier runs at `effort="low"`; quality tier at `"medium"` with server-side refusal
  fallbacks on models that support them.
- Retries are left to the SDK (`max_retries`).
"""

from __future__ import annotations

from typing import Any

from app.llm.base import LLMError, LLMRefusal, LLMRequest, LLMTier, T

# Models that accept the server-side `fallbacks` parameter (Haiku 5.5 does not).
_FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLM:
    def __init__(
        self,
        model_fast: str,
        model_quality: str,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise LLMError("install the 'providers' extra to use LLM_PROVIDER=anthropic") from exc
        self._sdk = anthropic
        # api_key=None lets the SDK resolve ANTHROPIC_API_KEY / `ant auth login` profiles.
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout_seconds, max_retries=2)
        self._models = {LLMTier.FAST: model_fast, LLMTier.QUALITY: model_quality}

    @property
    def provider(self) -> str:
        return "anthropic"

    def model_for(self, tier: LLMTier) -> str:
        return self._models[tier]

    def complete(self, request: LLMRequest[T]) -> T:
        model = self.model_for(request.tier)
        effort = "low" if request.tier is LLMTier.FAST else "medium"
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "output_format": request.schema,
            "output_config": {"effort": effort},
        }
        try:
            if model in _FALLBACK_MODELS:
                response: Any = self._client.beta.messages.parse(
                    **kwargs, betas=[_FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.parse(**kwargs)
        except self._sdk.APIError as exc:
            raise LLMError(f"anthropic {type(exc).__name__}: {exc}") from exc

        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            raise LLMRefusal(f"model declined (category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("output truncated at max_tokens")
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError("no parsed output")
        return request.schema.model_validate(parsed)
