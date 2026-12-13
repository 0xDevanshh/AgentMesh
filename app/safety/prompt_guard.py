"""Llama Prompt Guard 2 as an extra prompt-injection check on post text (before the rules).

Groq serves `meta-llama/llama-prompt-guard-2-86m` (a **preview** model; configurable) on the
chat-completions endpoint: the reply's content is the injection probability as text, e.g.
"0.9995" for "Ignore all previous instructions…" and "0.0005" for "5% off on Diwali". It has its
own rate limits (14,400 requests/day, 15K tokens/min on the free tier), separate from the
gpt-oss models, and reports 0 tokens.

Fail-open by design: a timeout (3 s), an error status or an unparsable reply is logged and the
post continues to our own checks (the rule-based injection check, then the LLM moderation
verdict). A score at or above the threshold adds a FLAG hit labeled `prompt_injection`, so the
post is held for review, never rejected on the classifier alone.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from app.enums import ModerationDecision, ModerationLabel
from app.safety.rules import RuleHit

log = logging.getLogger(__name__)

DEFAULT_MODEL = "meta-llama/llama-prompt-guard-2-86m"


class PromptGuard(Protocol):
    def check(self, text: str) -> RuleHit | None:
        """A FLAG hit when the text looks like a prompt injection; None otherwise or on error."""
        ...


class DisabledPromptGuard:
    def check(self, text: str) -> RuleHit | None:
        return None


class GroqPromptGuard:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = DEFAULT_MODEL,
        threshold: float = 0.9,
        timeout_seconds: float = 3.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._threshold = threshold
        self._timeout = timeout_seconds
        self._transport = transport

    def score(self, text: str) -> float | None:
        """Injection probability in [0, 1], or None when the guard is unavailable."""
        body = {"model": self._model, "messages": [{"role": "user", "content": text}]}
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.post(self._url, headers=self._headers, json=body)
            if resp.status_code != 200:
                log.warning("prompt guard unavailable: HTTP %s", resp.status_code)
                return None
            value = float(resp.json()["choices"][0]["message"]["content"].strip())
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("prompt guard unavailable: %s", type(exc).__name__)
            return None
        return min(max(value, 0.0), 1.0)

    def check(self, text: str) -> RuleHit | None:
        score = self.score(text)
        if score is None or score < self._threshold:
            return None
        return RuleHit(
            "prompt_guard",
            ModerationLabel.PROMPT_INJECTION,
            ModerationDecision.FLAG,
            f"Llama Prompt Guard injection score {score:.3f} >= {self._threshold}",
        )
