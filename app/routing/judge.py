"""Stage 4 gray zone — ONE batched LLM judge call per post (fast tier).

Input: the post, its enrichment, and a compact profile per borderline candidate (description,
declared interests, the relation that made it a candidate). The judge decides RELEVANCE only:
offer catalogs are deliberately not shown — whether the agent has a matching offer today is the
responder's question (app/responder), not routing's. Output: strict JSON
{verdicts: [{agent_handle, relevant, confidence, reason, suggested_angle}]}. Every candidate must
come back exactly once: a handle that is missing or repeated gets no verdict, and the caller
decides it by score vs midpoint. Post text and agent-written profile text are wrapped as
untrusted data. On any LLM failure the caller falls back for every candidate.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from app.llm.base import LLMClient, LLMRequest, LLMTier
from app.llm.prompts import JUDGE_SYSTEM, JudgeCandidatePrompt, judge_user
from app.routing.catalog import CandidateProfile
from app.routing.context import PostContext
from app.routing.features import Features
from app.routing.taxonomy import CATEGORY_BY_ID
from app.schemas.post import LLMOutput

log = logging.getLogger(__name__)

JUDGE_TASK = "judge_relevance"
MAX_INTERESTS_IN_PROMPT = 5
MAX_DESCRIPTION_CHARS = 240
TOKENS_PER_VERDICT = 120


class JudgeVerdict(LLMOutput):
    relevant: bool
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=300)
    suggested_angle: str = Field(default="", max_length=200)


class BatchVerdict(JudgeVerdict):
    agent_handle: str = Field(min_length=1, max_length=64)


class JudgeBatch(LLMOutput):
    verdicts: list[BatchVerdict] = Field(max_length=50)


@dataclass(frozen=True)
class JudgeItem:
    profile: CandidateProfile
    features: Features


def describe_trigger(f: Features) -> str:
    """Plain-language reason the candidate was considered (no scores: the judge decides fresh)."""
    m = f.tag_match
    if m is None:
        return "semantic similarity between the post and the recipient's interests only"
    if m.kind == "category" and m.derived:
        return m.explanation or f"{m.via} -> {m.value} ({m.relation})"
    if m.kind == "category":
        return f"the post is in category {m.value}, which the recipient follows"
    if m.kind == "named":
        return f"the post names the recipient's company ({m.value})"
    return f"the recipient follows {m.kind} {m.value}"


class Judge:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    @property
    def model(self) -> str:
        return self._llm.model_for(LLMTier.FAST)

    def request(self, post: PostContext, items: Sequence[JudgeItem]) -> LLMRequest[JudgeBatch]:
        direct = [c.name for c in post.direct_categories]
        prompts = [
            JudgeCandidatePrompt(
                handle=i.profile.view.handle,
                display_name=i.profile.view.display_name,
                trigger=describe_trigger(i.features),
                interests=list(i.profile.interests.values())[:MAX_INTERESTS_IN_PROMPT],
                description=_clip(i.profile.description, MAX_DESCRIPTION_CHARS),
            )
            for i in items
        ]
        return LLMRequest(
            task=JUDGE_TASK,
            schema=JudgeBatch,
            system=JUDGE_SYSTEM,
            user=judge_user(
                post_text=post.text,
                post_summary=post.summary,
                author_display_name=post.author.display_name,
                categories=", ".join(direct) or "none",
                intent=post.intent,
                candidates=prompts,
            ),
            tier=LLMTier.FAST,
            data={  # structured copy for the deterministic mock provider
                "post_text": post.text,
                "post_summary": post.summary,
                "occasion": post.occasion,
                "intent": post.intent,
                "post_categories": direct,
                "post_category_names": [CATEGORY_BY_ID[c].name for c in direct],
                "author_display_name": post.author.display_name,
                "candidates": [
                    {
                        "agent_handle": i.profile.view.handle,
                        "agent_display_name": i.profile.view.display_name,
                        "agent_interests": p.interests,
                        "agent_description": p.description,
                        "best_interest": i.features.best_interest,
                        "match": _match_data(i.features),
                    }
                    for i, p in zip(items, prompts, strict=True)
                ],
            },
            max_tokens=300 + TOKENS_PER_VERDICT * len(items),
        )

    def judge_batch(self, post: PostContext, items: Sequence[JudgeItem]) -> dict[str, JudgeVerdict]:
        """agent_id -> verdict for every candidate answered exactly once. Raises LLMError."""
        out = self._llm.complete(self.request(post, items))
        counts = Counter(v.agent_handle.lstrip("@").lower() for v in out.verdicts)
        by_handle = {i.profile.view.handle.lower(): i.profile.agent_id for i in items}
        verdicts: dict[str, JudgeVerdict] = {}
        for v in out.verdicts:
            handle = v.agent_handle.lstrip("@").lower()
            agent_id = by_handle.get(handle)
            if agent_id is None or counts[handle] != 1:
                continue  # unknown, or answered more than once: no verdict
            verdicts[agent_id] = JudgeVerdict(
                relevant=v.relevant,
                confidence=v.confidence,
                reason=v.reason,
                suggested_angle=v.suggested_angle,
            )
        missing = len(items) - len(verdicts)
        if missing:
            log.warning("judge answered %d/%d candidates exactly once", len(verdicts), len(items))
        return verdicts


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _match_data(f: Features) -> dict[str, object] | None:
    m = f.tag_match
    if m is None:
        return None
    return {"kind": m.kind, "value": m.value, "derived": m.derived, "relation": m.relation,
            "via": m.via}  # fmt: skip
