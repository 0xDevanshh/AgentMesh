"""Judge verdicts cached per (judge prompt, model, post, agent) instead of per batch.

A batch-level cache only helps when the exact same set of candidates comes back. The warm run
moves a few agents in or out of a post's judge band, which changes the batch and would re-judge
every candidate. Verdicts are per pair, so this judge answers the pairs it already has from disk
and sends ONE batched call for the rest (no call at all when every pair is cached).

Valid only while the judge prompt is unchanged: the key includes `judge_prompt_fingerprint()`
(manual version + hash of the rubric) and the model. A verdict judged inside a smaller batch can
differ slightly from one judged in a larger batch; both are real answers of the same prompt.
Entries hold the parsed verdict only (no headers, no keys).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from app.llm.base import LLMClient
from app.llm.prompts import judge_prompt_fingerprint
from app.routing.context import PostContext
from app.routing.judge import Judge, JudgeItem, JudgeVerdict


class PairCachedJudge(Judge):
    def __init__(self, llm: LLMClient, cache_dir: Path, *, plan: bool = False) -> None:
        super().__init__(llm)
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
        if not todo:
            return verdicts
        if self._plan:
            self._planned |= {(post.post_id, i.profile.view.handle) for i in todo}
        fresh = super().judge_batch(post, todo)  # one call; raises LLMError for the caller
        for i in todo:
            v = fresh.get(i.profile.agent_id)
            if v is None:
                continue  # not answered exactly once: the engine's midpoint fallback applies
            path = self._path(post.post_id, i.profile.view.handle)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(v.model_dump(mode="json"), ensure_ascii=False) + "\n")
            verdicts[i.profile.agent_id] = v
        return verdicts
