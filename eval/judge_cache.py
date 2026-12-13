"""Judge verdicts cached per (judge prompt, model, post, agent) instead of per batch.

A batch-level cache only helps when the exact same set of candidates comes back. The warm run
moves a few agents in or out of a post's judge band, which changes the batch and would re-judge
every candidate. Verdicts are per pair, so this judge answers the pairs it already has from disk
and sends ONE batched call for the rest (no call at all when every pair is cached).

Valid only while the judge prompt is unchanged: the key includes `judge_prompt_fingerprint()`
(manual version + hash of the rubric) and the model. A verdict judged inside a smaller batch can
differ slightly from one judged in a larger batch; both are real answers of the same prompt.
Entries hold the parsed verdict only (no headers, no keys). Each real call's measured usage
(tokens, cost, latency, rate-limit wait) is stored per (post, phase) next to the verdicts and
replayed into the ledger on later runs, so answering from this cache never hides what the
judge cost.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from app.llm.base import LLMClient
from app.llm.prompts import judge_prompt_fingerprint
from app.routing.context import PostContext
from app.routing.judge import Judge, JudgeItem, JudgeVerdict
from eval.llm_cache import CachingLLM, LedgerEntry


class PairCachedJudge(Judge):
    def __init__(
        self,
        llm: LLMClient,
        cache_dir: Path,
        *,
        plan: bool = False,
        ledger: CachingLLM | None = None,
    ) -> None:
        super().__init__(llm)
        self._ledger = ledger  # where call usage is recorded / replayed (its `tag` = post:phase)
        # Dry-run planning: pairs an earlier (refused) call already covers count as cached, so
        # the warm run isn't charged again for verdicts the cold run will fetch.
        self._plan = plan
        self._planned: set[tuple[str, str]] = set()
        version = hashlib.sha256(f"{judge_prompt_fingerprint()}|{self.model}".encode())
        self._dir = cache_dir / "judge_pairs" / version.hexdigest()[:16]
        self.pair_hits = 0
        self.pair_misses = 0

    def _path(self, post_id: str, handle: str) -> Path:
        return self._dir / post_id / f"{handle}.json"

    def _calls_path(self, post_id: str) -> Path | None:
        if self._ledger is None:
            return None
        phase = self._ledger.tag.split(":", 1)[-1] or "judge"
        return self._dir / post_id / f"_calls-{phase}.json"

    def _replay(self, path: Path | None) -> list[dict[str, object]]:
        """Re-add the stored usage of earlier calls for this (post, phase) to the ledger."""
        if path is None or self._ledger is None or not path.exists():
            return []
        stored: list[dict[str, object]] = json.loads(path.read_text())
        for d in stored:
            entry = LedgerEntry(**d)  # type: ignore[arg-type]
            self._ledger.ledger.append(replace(entry, cached=True, tag=self._ledger.tag))
        return stored

    def judge_batch(self, post: PostContext, items: Sequence[JudgeItem]) -> dict[str, JudgeVerdict]:
        verdicts: dict[str, JudgeVerdict] = {}
        todo: list[JudgeItem] = []
        for i in items:
            path = self._path(post.post_id, i.profile.view.handle)
            if path.exists():
                verdicts[i.profile.agent_id] = JudgeVerdict.model_validate_json(path.read_text())
            elif (post.post_id, i.profile.view.handle) not in self._planned:
                todo.append(i)
        self.pair_hits += len(items) - len(todo)
        self.pair_misses += len(todo)
        calls = None if self._plan else self._calls_path(post.post_id)
        if not todo:
            self._replay(calls)
            return verdicts
        if self._plan:
            self._planned |= {(post.post_id, i.profile.view.handle) for i in todo}
        start = len(self._ledger.ledger) if self._ledger is not None else 0
        fresh = super().judge_batch(post, todo)  # one call; raises LLMError for the caller
        if calls is not None and self._ledger is not None:
            new = [asdict(e) for e in self._ledger.ledger[start:]]
            old = self._replay(calls)
            calls.parent.mkdir(parents=True, exist_ok=True)
            calls.write_text(json.dumps(old + new, indent=1) + "\n")
        for i in todo:
            v = fresh.get(i.profile.agent_id)
            if v is None:
                continue  # not answered exactly once: the engine's midpoint fallback applies
            path = self._path(post.post_id, i.profile.view.handle)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(v.model_dump(mode="json"), ensure_ascii=False) + "\n")
            verdicts[i.profile.agent_id] = v
        return verdicts
