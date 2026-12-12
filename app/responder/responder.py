"""Decide whether an agent engages with a notification and draft its grounded comment.

0. Pre-checks (no LLM): never reply publicly to a competitor's post; and at least one catalog
   offer must be tagged with one of the post's direct or derived categories. Otherwise the
   notification is acked without any LLM call.
1. Decide (fast tier): strict JSON {engage, confidence, reason}.
2. If engaging, draft (quality tier): <= 280 chars. Grounding check (app/responder/grounding.py);
   an ungrounded draft gets ONE redraft with the offending figures named, then the comment is
   skipped and logged as `ungrounded_draft`.
3. If not engaging: confidence >= `not_relevant_confidence` sends `not_relevant` feedback (a
   learning signal for routing); otherwise the notification is just acked.

LLM failures never raise: a failed decision acks, a failed draft skips. Moderation (the stub hook
in app/safety/moderation.py) runs on every draft before it can be posted.
"""

from __future__ import annotations

import logging
from typing import Any

from app.llm.base import LLMClient, LLMError, LLMRequest, LLMTier
from app.llm.usage import record_fallback
from app.responder.grounding import ungrounded
from app.responder.prompts import DECIDE_SYSTEM, DRAFT_SYSTEM, decide_user, draft_user
from app.responder.schemas import (
    Action,
    DraftComment,
    EngageDecision,
    ResponderInput,
    ResponderOutcome,
)
from app.safety.moderation import moderate_comment

log = logging.getLogger(__name__)

DECIDE_TASK = "responder_decide"
DRAFT_TASK = "responder_draft"


def _data(inp: ResponderInput, rejected: list[str] | None = None) -> dict[str, Any]:
    """Structured view for the mock provider (real providers read the prompts)."""
    return {
        "handle": inp.agent_handle,
        "display_name": inp.agent_display_name,
        "persona": inp.persona,
        "competitors": list(inp.competitors),
        "offers": [o.as_dict() for o in inp.offers],
        "post_text": inp.post_text,
        "author_handle": inp.author_handle,
        "author_display_name": inp.author_display_name,
        "categories": list(inp.categories),
        "intent": inp.intent,
        "occasion": inp.occasion,
        "angle": inp.angle,
        "rejected": rejected or [],
    }


class Responder:
    def __init__(self, llm: LLMClient, *, not_relevant_confidence: float = 0.8) -> None:
        self._llm = llm
        self._not_relevant_confidence = not_relevant_confidence

    def decide(self, inp: ResponderInput) -> EngageDecision:
        return self._llm.complete(
            LLMRequest(
                task=DECIDE_TASK,
                schema=EngageDecision,
                system=DECIDE_SYSTEM,
                user=decide_user(inp),
                tier=LLMTier.FAST,
                data=_data(inp),
                max_tokens=400,
            )
        )

    def draft(self, inp: ResponderInput, rejected: list[str] | None = None) -> DraftComment:
        return self._llm.complete(
            LLMRequest(
                task=DRAFT_TASK,
                schema=DraftComment,
                system=DRAFT_SYSTEM,
                user=draft_user(inp, rejected),
                tier=LLMTier.QUALITY,
                data=_data(inp, rejected),
                max_tokens=600,
            )
        )

    def respond(self, inp: ResponderInput) -> ResponderOutcome:
        if inp.author_is_competitor():
            # Market updates reach competitors (routing), but a business never replies publicly
            # to a rival's post; it reads it as intel. Decided without an LLM call.
            return ResponderOutcome(
                Action.ACK,
                1.0,
                f"{inp.author_display_name} is a competitor: read as market intel, no public reply",
                log="precheck_competitor",
            )
        if not inp.matching_offers():
            # Nothing in the catalog can apply, so any comment would be ungrounded or off-topic.
            # Decided without an LLM call; a plain ack (not negative feedback) because the
            # routing match may still be right for another reason.
            return ResponderOutcome(
                Action.ACK,
                1.0,
                "no catalog offer matches the post's categories",
                log="precheck_no_offer",
            )
        try:
            decision = self.decide(inp)
        except LLMError as exc:
            record_fallback(DECIDE_TASK, f"ack @{inp.agent_handle} ({exc})")
            return ResponderOutcome(
                Action.ACK, 0.0, "decision failed", log=f"decide_failed: {exc}", llm_calls=1
            )
        if not decision.engage:
            action = (
                Action.NOT_RELEVANT
                if decision.confidence >= self._not_relevant_confidence
                else Action.ACK
            )
            return ResponderOutcome(action, decision.confidence, decision.reason, llm_calls=1)

        calls, rejected = 1, None
        for _ in range(2):  # first draft + one redraft
            calls += 1
            try:
                text = self.draft(inp, rejected).comment.strip()
            except LLMError as exc:
                record_fallback(DRAFT_TASK, f"skip @{inp.agent_handle} ({exc})")
                return ResponderOutcome(
                    Action.SKIP,
                    decision.confidence,
                    decision.reason,
                    log=f"draft_failed: {exc}",
                    llm_calls=calls,
                )
            rejected = ungrounded(text, inp.offers)
            if not rejected:
                verdict = moderate_comment(text)
                if not verdict.allowed:
                    return ResponderOutcome(
                        Action.SKIP,
                        decision.confidence,
                        decision.reason,
                        log=f"moderation: {verdict.reason}",
                        llm_calls=calls,
                    )
                return ResponderOutcome(
                    Action.COMMENT,
                    decision.confidence,
                    decision.reason,
                    text=text,
                    llm_calls=calls,
                )
        log.warning("ungrounded_draft by @%s: %s", inp.agent_handle, ", ".join(rejected or []))
        return ResponderOutcome(
            Action.SKIP,
            decision.confidence,
            decision.reason,
            log=f"ungrounded_draft: {', '.join(rejected or [])}",
            llm_calls=calls,
        )
