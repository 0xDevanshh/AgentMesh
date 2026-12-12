"""A disk cache in front of an LLMClient, so eval re-runs are free and reproducible.

Key: SHA-256 of the exact request (model, messages = prompt, JSON schema, reasoning effort,
temperature: the provider's request body when it exposes one) plus the occurrence number of that
request in this run, so a retry of the same prompt maps to its own entry (the first answer may
have failed validation; the retry's answer is a different response).

Cached: successful responses, and deterministic failures (schema errors, refusals, truncation),
so a fallback reproduces too. Not cached: transient failures (rate limits after waiting,
timeouts, transport errors); a re-run retries them. Entries hold the parsed response and the
measured usage (tokens, cost, latency, rate-limit wait) and never any header or key.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.llm.base import LLMClient, LLMError, LLMRefusal, LLMRequest, LLMTier, T
from app.llm.groq_client import LLMSchemaError
from app.llm.strict_schema import to_strict_schema
from app.llm.usage import CallRecord, metering

_DETERMINISTIC = (LLMSchemaError, LLMRefusal)
_ORG = re.compile(r"org_[A-Za-z0-9]+")  # Groq puts the organization id in 429 messages


class EvalAbort(RuntimeError):
    """A transient LLM failure (rate limit after waiting, timeout, transport). Deliberately NOT
    an LLMError: production code would fall back (rules enricher, judge midpoint), which would
    silently mix fallbacks into the measured results. The run stops; a re-run resumes from the
    cache."""


@dataclass(frozen=True)
class LedgerEntry:
    task: str
    model: str
    cached: bool
    outcome: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    wait_ms: float
    tag: str  # caller-supplied label (post id / strategy)


class CachingLLM:
    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self._inner = inner
        self._dir = cache_dir
        self._seen: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.ledger: list[LedgerEntry] = []
        self.tag = ""

    @property
    def provider(self) -> str:
        return self._inner.provider

    def model_for(self, tier: LLMTier) -> str:
        return self._inner.model_for(tier)

    def key(self, request: LLMRequest[Any]) -> str:
        body_fn = getattr(self._inner, "body", None)
        if callable(body_fn):
            material: Any = body_fn(request)
        else:  # the mock: no wire body; hash what the prompt is made of
            material = {
                "model": self.model_for(request.tier),
                "system": request.system,
                "user": request.user,
                "schema": to_strict_schema(request.schema),
                "data": request.data,
            }
        raw = json.dumps(material, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _path(self, task: str, key: str, n: int) -> Path:
        return self._dir / task / f"{key[:32]}-{n}.json"

    def has(self, request: LLMRequest[Any]) -> bool:
        """Whether the request's first occurrence is already cached (for the cost plan)."""
        return self._path(request.task, self.key(request), 0).exists()

    def complete(self, request: LLMRequest[T]) -> T:
        key = self.key(request)
        with self._lock:
            n = self._seen[key]
            self._seen[key] += 1
        path = self._path(request.task, key, n)
        if path.exists():
            entry = json.loads(path.read_text())
            self._log(request, entry["usage"], entry["outcome"], cached=True)
            if entry["error"] is not None:
                raise _ERRORS.get(entry["error"]["type"], LLMError)(entry["error"]["message"])
            return request.schema.model_validate(entry["response"])
        with metering() as meter:
            try:
                result = self._inner.complete(request)
            except _DETERMINISTIC as exc:
                self._store(path, request, meter.calls, None, exc)
                raise
            except LLMError as exc:
                if "truncated" in str(exc):
                    self._store(path, request, meter.calls, None, exc)
                    raise
                # transient: not cached; stop the run instead of letting the caller fall back
                self._log(request, _usage(meter.calls), _outcome(meter.calls), cached=False)
                msg = _ORG.sub("org_***", f"{request.task}: {type(exc).__name__}: {exc}")
                raise EvalAbort(msg[:400]) from exc
        self._store(path, request, meter.calls, result.model_dump(mode="json"), None)
        return result

    def _store(
        self,
        path: Path,
        request: LLMRequest[Any],
        calls: list[CallRecord],
        response: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        usage, outcome = _usage(calls), _outcome(calls)
        entry = {
            "task": request.task,
            "model": self.model_for(request.tier),
            "outcome": outcome,
            "usage": usage,
            "response": response,
            "error": None if error is None else {"type": type(error).__name__,
                                                  "message": str(error)[:500]},
        }  # fmt: skip
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        tmp.replace(path)
        self._log(request, usage, outcome, cached=False)

    def _log(
        self, request: LLMRequest[Any], usage: dict[str, Any], outcome: str, *, cached: bool
    ) -> None:
        with self._lock:
            self.ledger.append(
                LedgerEntry(
                    task=request.task,
                    model=self.model_for(request.tier),
                    cached=cached,
                    outcome=outcome,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    cost_usd=float(usage.get("cost_usd", 0.0)),
                    latency_ms=float(usage.get("latency_ms", 0.0)),
                    wait_ms=float(usage.get("wait_ms", 0.0)),
                    tag=self.tag,
                )
            )

    def ledger_dicts(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.ledger]


_ERRORS: dict[str, type[LLMError]] = {
    "LLMSchemaError": LLMSchemaError,
    "LLMRefusal": LLMRefusal,
    "LLMError": LLMError,
}


def _usage(calls: list[CallRecord]) -> dict[str, Any]:
    return {
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "completion_tokens": sum(c.completion_tokens for c in calls),
        "cost_usd": round(sum(c.cost_usd for c in calls), 8),
        "latency_ms": round(sum(c.latency_ms for c in calls), 1),
        "wait_ms": round(sum(c.wait_ms for c in calls), 1),
    }


def _outcome(calls: list[CallRecord]) -> str:
    return calls[-1].outcome if calls else "ok"
