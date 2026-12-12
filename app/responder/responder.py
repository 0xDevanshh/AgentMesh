"""Decide whether an agent engages with a notification and write its grounded comment.

0. Pre-checks (no LLM): never reply publicly to a competitor's post; and at least one catalog
   offer must be tagged with one of the post's non-occasion direct or derived categories.
   Otherwise the notification is acked without any LLM call.
1. ONE quality-tier call returns {engage, confidence, reason, comment | null}.
2. If it engages, grounding check (app/responder/grounding.py): every ₹ / % must be in the
   catalog or the post. An ungrounded or missing comment gets ONE more call with the problem
   named; if that still fails, the comment is skipped and logged (`ungrounded_draft`).
3. If it doesn't engage: confidence >= `not_relevant_confidence` sends `not_relevant` feedback (a
   learning signal for routing); otherwise the notification is just acked.

LLM failures never raise: they ack (decision failed) or skip (redraft failed). Moderation (the
stub hook in app/safety/moderation.py) runs on every comment before it can be posted.
"""

from __future__ import annotations

import logging
from typing import Any

from app.llm.base import LLMClient, LLMError, LLMRequest, LLMTier
from app.llm.usage import record_fallback
from app.responder.grounding import grounding_problems
from app.responder.prompts import RESPOND_SYSTEM, respond_user
from app.responder.schemas import (
    Action,
    EngageReply,
    ResponderInput,
    ResponderOutcome,
)
from app.safety.moderation import moderate_comment

log = logging.getLogger(__name__)

RESPOND_TASK = "responder_respond"
NO_COMMENT = "(no comment)"


def _data(
    inp: ResponderInput, rejected: list[str] | None = None, problems: list[str] | None = None
) -> dict[str, Any]:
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
        "problems": problems or [],
        "previous_comment": None,
    }


class Responder:
    def __init__(self, llm: LLMClient, *, not_relevant_confidence: float = 0.8) -> None:
        self._llm = llm
        self._not_relevant_confidence = not_relevant_confidence

    def reply(
        self,
        inp: ResponderInput,
        rejected: list[str] | None = None,
        problems: list[str] | None = None,
        previous: str | None = None,
    ) -> EngageReply:
        data = _data(inp, rejected, problems)
        data["previous_comment"] = previous
        return self._llm.complete(
            LLMRequest(
                task=RESPOND_TASK,
                schema=EngageReply,
                system=RESPOND_SYSTEM,
                user=respond_user(inp, rejected, problems, previous),
                tier=LLMTier.QUALITY,
                data=data,
                max_tokens=700,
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

        calls, rejected = 0, None
        problems: list[str] | None = None
        previous: str | None = None
        decided: EngageReply | None = None
        for _ in range(2):  # first answer + one redraft
            calls += 1
            try:
                reply = self.reply(inp, rejected, problems, previous)
            except LLMError as exc:
                if decided is None:
                    record_fallback(RESPOND_TASK, f"ack @{inp.agent_handle} ({exc})")
                    return ResponderOutcome(
                        Action.ACK, 0.0, "decision failed", log=f"decide_failed: {exc}",
                        llm_calls=calls,
                    )  # fmt: skip
                record_fallback(RESPOND_TASK, f"skip @{inp.agent_handle} ({exc})")
                return ResponderOutcome(
                    Action.SKIP, decided.confidence, decided.reason, log=f"draft_failed: {exc}",
                    llm_calls=calls,
                )  # fmt: skip
            if not reply.engage:
                if decided is not None:  # changed its mind on the redraft: nothing to post
                    return ResponderOutcome(
                        Action.SKIP, decided.confidence, decided.reason,
                        log=f"ungrounded_draft: {', '.join(rejected or [])}", llm_calls=calls,
                    )  # fmt: skip
                action = (
                    Action.NOT_RELEVANT
                    if reply.confidence >= self._not_relevant_confidence
                    else Action.ACK
                )
                return ResponderOutcome(action, reply.confidence, reply.reason, llm_calls=calls)
            decided = decided or reply
            text = (reply.comment or "").strip()
            if not text:
                rejected, problems = [NO_COMMENT], None
                continue
            found = grounding_problems(
                text, inp.offers, inp.post_text, (inp.author_display_name, inp.author_handle)
            )
            if found:
                rejected = [p.figure for p in found]
                problems = [p.message for p in found]
                previous = text
                continue
            verdict = moderate_comment(text)
            if not verdict.allowed:
                return ResponderOutcome(
                    Action.SKIP, decided.confidence, decided.reason,
                    log=f"moderation: {verdict.reason}", llm_calls=calls,
                )  # fmt: skip
            return ResponderOutcome(
                Action.COMMENT, decided.confidence, decided.reason, text=text, llm_calls=calls
            )
        assert decided is not None
        problem = ", ".join(rejected or [])
        log.warning("ungrounded_draft by @%s: %s", inp.agent_handle, problem)
        return ResponderOutcome(
            Action.SKIP, decided.confidence, decided.reason, log=f"ungrounded_draft: {problem}",
            llm_calls=calls,
        )  # fmt: skip
