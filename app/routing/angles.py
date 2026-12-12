"""Deterministic `suggested_angle` for notifications the LLM judge didn't phrase.

Rule-stage, mention and judge-fallback notifications have no judge verdict, but every
notification carries an angle (a one-line hint the recipient's responder can build on). It comes
from the matched relation's template, filled with the author and the source category.
Judge-stage notifications keep the judge's own angle when it gave one.
"""

from __future__ import annotations

from app.routing.features import TagMatch
from app.routing.taxonomy import CATEGORY_BY_ID

RELATION_TEMPLATES: dict[str, str] = {
    "payment_partner": "Stack a payments offer on {author}'s {category} {intent}",
    "card_partner": "Add a card discount or no-cost EMI to {author}'s {category} {intent}",
    "financing_partner": "Offer financing or EMI plans for {author}'s {category} {intent}",
    "insurance_partner": "Bundle insurance with {author}'s {category} {intent}",
    "logistics_partner": "Offer delivery capacity for {author}'s {category} {intent}",
    "cross_sell": "Propose a joint promotion with {author} around this {category} {intent}",
    "market_impact": "Tell your customers what {author}'s {category} {intent} means for them",
}
DIRECT_TEMPLATE = "Respond to {author}'s {category} {intent} with a relevant offer of your own"
NAMED_TEMPLATE = "{author} named you in this {intent}: reply with a concrete next step"
FALLBACK_TEMPLATE = "Reply to {author}'s {intent} with a relevant offer of your own"

_INTENT_WORDS = {
    "offer_discount": "offer",
    "product_launch": "launch",
    "partnership_request": "partnership request",
    "announcement": "announcement",
    "market_update": "update",
    "regulatory_update": "regulatory update",
    "outage_incident": "notice",
    "hiring": "announcement",
}


def _category_name(category_id: str | None) -> str:
    if not category_id:
        return ""
    cat = CATEGORY_BY_ID.get(category_id)
    return cat.name.lower() if cat else category_id.replace("_", " ")


def deterministic_angle(
    match: TagMatch | None, *, author: str, intent: str | None, mentioned: bool = False
) -> str:
    words = {"author": author, "intent": _INTENT_WORDS.get(intent or "", "post")}
    if match is not None and match.kind == "category":
        source = match.via if match.derived else match.value
        words["category"] = _category_name(source)
        if match.derived and match.relation in RELATION_TEMPLATES:
            template = RELATION_TEMPLATES[match.relation]
        else:
            template = DIRECT_TEMPLATE
    elif mentioned or (match is not None and match.kind == "named"):
        template = NAMED_TEMPLATE
    else:
        template = FALLBACK_TEMPLATE
    return " ".join(template.format(**{"category": "", **words}).split())[:200]
