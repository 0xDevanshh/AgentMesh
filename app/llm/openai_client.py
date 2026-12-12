"""OpenAI provider (official SDK, structured outputs). Lazy import.

Not exercised by the test suite (needs a key); kept minimal.
"""

from __future__ import annotations

from typing import Any

from app.llm.base import LLMError, LLMRefusal, LLMRequest, LLMTier, T


class OpenAILLM:
    def __init__(
        self,
        model_fast: str | None,
        model_quality: str | None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not model_fast or not model_quality:
            raise LLMError("set OPENAI_MODEL_FAST and OPENAI_MODEL_QUALITY")
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise LLMError("install the 'providers' extra to use LLM_PROVIDER=openai") from exc
        self._sdk = openai
        self._client = openai.OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=2)
        self._models = {LLMTier.FAST: model_fast, LLMTier.QUALITY: model_quality}

    @property
    def provider(self) -> str:
        return "openai"

    def model_for(self, tier: LLMTier) -> str:
        return self._models[tier]

    def complete(self, request: LLMRequest[T]) -> T:
        try:
            completion: Any = self._client.chat.completions.parse(
                model=self.model_for(request.tier),
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.user},
                ],
                response_format=request.schema,
            )
        except self._sdk.OpenAIError as exc:
            raise LLMError(f"openai {type(exc).__name__}: {exc}") from exc
        message = completion.choices[0].message
        if getattr(message, "refusal", None):
            raise LLMRefusal(str(message.refusal))
        if message.parsed is None:
            raise LLMError("no parsed output")
        return request.schema.model_validate(message.parsed)
