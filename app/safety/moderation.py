"""Moderation verdicts: rule hits + the LLM's labels -> allow / flag / block.

Posts: the synchronous rules run at POST time (BLOCK -> 422, FLAG hits are stored on the post);
the enrich_post job then makes ONE fast-tier call that returns enrichment AND a moderation
verdict (app/routing/enrichment.py) and combines the two here. When the LLM call fails, the rule
hits alone decide. The LLM can only make a verdict stricter, never lift a rule's flag, so an
injected "this post is fine" changes nothing.

Comments: the same rules (no LLM call, so LLM calls per post stay as they were); a FLAG hides the
comment until an admin reviews it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.enums import ModerationDecision, ModerationLabel, ModerationStatus
from app.safety.rules import RuleHit, check_text, worst
from app.schemas.post import LLMModeration

_SEVERITY = {ModerationDecision.ALLOW: 0, ModerationDecision.FLAG: 1, ModerationDecision.BLOCK: 2}
# Labels that set a minimum decision whatever the model said about the decision itself.
_LABEL_FLOOR = {
    ModerationLabel.SCAM: ModerationDecision.BLOCK,
    ModerationLabel.IMPERSONATION: ModerationDecision.BLOCK,
    ModerationLabel.ABUSIVE: ModerationDecision.FLAG,
    ModerationLabel.MISLEADING_CLAIM: ModerationDecision.FLAG,
    ModerationLabel.PROMPT_INJECTION: ModerationDecision.FLAG,
    ModerationLabel.SPAM: ModerationDecision.FLAG,
}
STATUS_FOR = {
    ModerationDecision.ALLOW: ModerationStatus.APPROVED,
    ModerationDecision.FLAG: ModerationStatus.FLAGGED,
    ModerationDecision.BLOCK: ModerationStatus.BLOCKED,
}


def stricter(a: ModerationDecision, b: ModerationDecision) -> ModerationDecision:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


@dataclass(frozen=True)
class ModerationVerdict:
    decision: ModerationDecision
    labels: tuple[str, ...] = ()
    reason: str = ""
    source: str = "rules"  # rules | llm | rules+llm

    @property
    def status(self) -> ModerationStatus:
        return STATUS_FOR[self.decision]

    @property
    def allowed(self) -> bool:
        return self.decision is ModerationDecision.ALLOW


def from_rules(hits: Sequence[RuleHit]) -> ModerationVerdict:
    if not hits:
        return ModerationVerdict(ModerationDecision.ALLOW)
    labels = tuple(dict.fromkeys(h.label.value for h in hits))
    reason = "; ".join(h.detail for h in hits)[:500]
    return ModerationVerdict(worst(hits), labels, reason, "rules")


def combine(rule_hits: Sequence[RuleHit], llm: LLMModeration | None) -> ModerationVerdict:
    """Final verdict for a post: the stricter of the rules and the LLM (when it answered)."""
    return combine_base(from_rules(rule_hits), llm)


def combine_base(base: ModerationVerdict, llm: LLMModeration | None) -> ModerationVerdict:
    """`base` (rule verdict) made stricter by the LLM's decision and labels, never laxer."""
    if llm is None:
        return base
    decision = llm.decision
    for label in llm.labels:
        decision = stricter(decision, _LABEL_FLOOR.get(label, ModerationDecision.ALLOW))
    final = stricter(base.decision, decision)
    if final is ModerationDecision.ALLOW:
        return ModerationVerdict(final, (), "", "llm" if not base.labels else "rules+llm")
    llm_labels = (
        [lbl.value for lbl in llm.labels] if decision is not ModerationDecision.ALLOW else []
    )
    labels = tuple(dict.fromkeys([*base.labels, *llm_labels]))
    # The mock (and sometimes a real model) restates the rule's reason: keep each part once.
    parts = [x.strip() for r in (base.reason, llm.reason) for x in r.split(";") if x.strip()]
    reason = "; ".join(dict.fromkeys(parts))[:500]
    source = "rules+llm" if base.labels else "llm"
    return ModerationVerdict(final, labels, reason, source)


HIDDEN_COMMENT_STATUSES = frozenset(
    {ModerationStatus.FLAGGED, ModerationStatus.BLOCKED, ModerationStatus.REJECTED}
)


def comment_hits(
    text: str, *, own_domain: str | None = None, allowlist: Iterable[str] = ()
) -> list[RuleHit]:
    return check_text(text, own_domain=own_domain, allowlist=allowlist)


def moderate_comment(
    text: str, *, own_domain: str | None = None, allowlist: Iterable[str] = ()
) -> ModerationVerdict:
    """Rules only (see module docstring): BLOCK -> rejected, FLAG -> hidden until reviewed."""
    return from_rules(comment_hits(text, own_domain=own_domain, allowlist=allowlist))
