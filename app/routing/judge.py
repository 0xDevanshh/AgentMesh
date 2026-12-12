"""Stage 4 gray zone — LLM judge (fast tier): is this post relevant to this agent, and why?

Strict JSON {relevant, confidence, reason, suggested_angle}, schema-validated. Post text and the
recipient's self-description are wrapped as untrusted data. On any LLM failure the caller falls
back to the deterministic midpoint rule, so routing never blocks on the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field

from app.llm.base import LLMClient, LLMRequest, LLMTier
from app.llm.prompts import JUDGE_SYSTEM, judge_user
from app.routing.catalog import CandidateProfile
from app.routing.context import PostContext
from app.routing.features import Features
from app.routing.taxonomy import CATEGORY_BY_ID
from app.schemas.post import LLMOutput

MAX_INTERESTS_IN_PROMPT = 8


class JudgeVerdict(LLMOutput):
    relevant: bool
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=300)
    suggested_angle: str = Field(default="", max_length=200)


@dataclass(frozen=True)
class JudgeInput:
    post: PostContext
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

    def request(self, inp: JudgeInput) -> LLMRequest[JudgeVerdict]:
        post, profile, f = inp.post, inp.profile, inp.features
        interests = list(profile.interests.values())[:MAX_INTERESTS_IN_PROMPT]
        direct = [c.name for c in post.direct_categories]
        m = f.tag_match
        return LLMRequest(
            task="judge_relevance",
            schema=JudgeVerdict,
            system=JUDGE_SYSTEM,
            user=judge_user(
                post_text=post.text,
                post_summary=post.summary,
                author_display_name=post.author.display_name,
                categories=", ".join(direct) or "none",
                intent=post.intent,
                trigger=describe_trigger(f),
                agent_display_name=profile.view.display_name,
                agent_description=profile.description,
                agent_interests=interests,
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
                "agent_display_name": profile.view.display_name,
                "agent_interests": interests,
                "best_interest": f.best_interest,
                "match": None
                if m is None
                else {
                    "kind": m.kind,
                    "value": m.value,
                    "derived": m.derived,
                    "relation": m.relation,
                    "via": m.via,
                },
            },
            max_tokens=512,
        )

    def judge(self, inp: JudgeInput) -> JudgeVerdict:
        """Raises LLMError (incl. refusal) on failure."""
        return self._llm.complete(self.request(inp))
