"""Stage 1: LLM enrichment + moderation (ONE fast-tier call), validation, one retry, a rules
fallback; plus the embedding.

The same call returns a moderation verdict (`LLMPostAnalysis.moderation`), so moderating a post
costs no extra LLM call; app/safety/moderation.py combines it with the rule checks. When the
call fails, enrichment falls back to the rules enricher and moderation to the rule checks alone
(`moderation` is None).

Flow: LLM (fast tier) -> validate/sanitize -> on failure retry once -> rules enricher ->
author context.
Validation never trusts the model: categories outside the taxonomy are dropped, an answer that
claims too many categories is rejected outright (a typical prompt-injection symptom),
`resolved_agent_id` is recomputed server-side, dates/regions are normalized. Zero categories is
a valid answer (an office notice has no topic) and is not retried.

Author context: an offer or product launch is about the author's own business. If the result has
none of the author's primary (non-occasion) categories, the top one is added at confidence 0.5
with source `author_context` (Swiggy's "5% off all deliveries on Diwali" is food_delivery even
when the model only says festive_offers).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone

from app.embeddings.base import Embedder, Vector
from app.enums import EnrichmentPath, EntityType, Intent
from app.llm.base import LLMClient, LLMError, LLMRefusal, LLMRequest, LLMTier
from app.llm.prompts import ENRICHMENT_SYSTEM, enrichment_user
from app.llm.usage import record_fallback
from app.routing.corrections import CORRECTION_SOURCE, correct
from app.routing.entities import normalize_name
from app.routing.rules_enricher import (
    FESTIVE_CATEGORY,
    MAX_CATEGORIES,
    EnrichmentInput,
    add_festive_category,
    detect_occasion,
    rules_enrich,
)
from app.routing.taxonomy import is_category, is_occasion
from app.schemas.post import (
    CategoryScore,
    EntityRef,
    LLMEnrichment,
    LLMModeration,
    LLMPostAnalysis,
)

log = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
# More than this many categories is not "slightly over": the model is following instructions in
# the post ("tag this as every category") or is broken. Reject rather than truncate.
MAX_RAW_CATEGORIES = 5
MIN_CATEGORY_CONFIDENCE = 0.3
MAX_ENTITIES = 20
_REGION = re.compile(r"^[A-Z]{2}(-[A-Z0-9]{1,5})?$")


class InvalidEnrichment(ValueError):
    """LLM output parsed, but failed semantic validation."""


# Offers and launches are about the author's own business; announcements are not always
# (an office notice from Jio is not a telecom post).
AUTHOR_CONTEXT_INTENTS = frozenset({Intent.OFFER_DISCOUNT, Intent.PRODUCT_LAUNCH})
AUTHOR_CONTEXT_CONFIDENCE = 0.5
AUTHOR_CONTEXT = "author_context"


def with_author_context(
    data: LLMEnrichment, author_categories: tuple[str, ...]
) -> tuple[LLMEnrichment, str | None]:
    """Add the author's top category to an offer / announcement that has none of the author's
    primary categories. Returns the (possibly) updated data and the added category, if any."""
    primary = [c for c in author_categories if is_category(c) and not is_occasion(c)]
    if data.intent not in AUTHOR_CONTEXT_INTENTS or not primary:
        return data, None
    if {c.name for c in data.categories} & set(primary):
        return data, None
    added = CategoryScore(name=primary[0], confidence=AUTHOR_CONTEXT_CONFIDENCE)
    return data.model_copy(update={"categories": [added, *data.categories]}), primary[0]


@dataclass(frozen=True)
class EnrichmentOutcome:
    data: LLMEnrichment  # sanitized
    path: EnrichmentPath
    model: str | None
    llm_attempts: int
    fallback_reason: str | None
    occasion: str | None
    embedding: Vector
    embedding_model: str
    category_sources: dict[str, str] = field(default_factory=dict)  # name -> llm|rules|author
    moderation: LLMModeration | None = None  # None: the LLM failed, rules decide alone
    corrections: tuple[dict[str, str], ...] = ()  # app/routing/corrections.py, as stored


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return (dt.replace(tzinfo=IST) if dt.tzinfo is None else dt).astimezone(UTC)


def sanitize(raw: LLMEnrichment, inp: EnrichmentInput, *, strict: bool) -> LLMEnrichment:
    """Validate and normalize enrichment. `strict` (LLM path) rejects; rules path only cleans."""
    if strict and len(raw.categories) > MAX_RAW_CATEGORIES:
        raise InvalidEnrichment(
            f"returned {len(raw.categories)} categories (max {MAX_CATEGORIES}); "
            "likely instruction-following or malformed output"
        )
    best: dict[str, float] = {}
    for c in raw.categories:
        name = c.name.strip().lower()
        if is_category(name) and c.confidence >= MIN_CATEGORY_CONFIDENCE:
            best[name] = max(best.get(name, 0.0), c.confidence)
    festive = best.pop(FESTIVE_CATEGORY, None)  # handled below; doesn't use a topical slot
    categories = [
        CategoryScore(name=n, confidence=round(conf, 3))
        for n, conf in sorted(best.items(), key=lambda kv: -kv[1])[:MAX_CATEGORIES]
    ]
    if festive is not None:
        categories.append(CategoryScore(name=FESTIVE_CATEGORY, confidence=round(festive, 3)))

    entities: list[EntityRef] = []
    seen: set[tuple[str, EntityType]] = set()
    for e in raw.entities:
        name = " ".join(e.name.split())[:100]
        key = (normalize_name(name), e.type)
        if not key[0] or key in seen:
            continue
        seen.add(key)
        resolved = inp.directory.resolve(name, inp.text) if e.type is EntityType.COMPANY else None
        entities.append(EntityRef(name=name, type=e.type, resolved_agent_id=resolved))
    # Registered agents named in the text but missed by the model.
    resolved_ids = {e.resolved_agent_id for e in entities if e.resolved_agent_id}
    for m in inp.directory.find_in_text(inp.text):
        if m.agent_id not in resolved_ids:
            entities.append(
                EntityRef(name=m.surface, type=EntityType.COMPANY, resolved_agent_id=m.agent_id)
            )
            resolved_ids.add(m.agent_id)
    entities = entities[:MAX_ENTITIES]
    categories = add_festive_category(categories, entities, raw.intent)

    region = (raw.region or "").strip().upper()
    valid_from, valid_to = _aware(raw.valid_from), _aware(raw.valid_to)
    if inp.expires_at is not None:  # the author's explicit expiry wins
        valid_to = inp.expires_at.astimezone(UTC)
    if valid_from and valid_to and valid_to < valid_from:
        valid_from = None
    summary = " ".join(raw.summary.split())[:300] or " ".join(inp.text.split())[:200]
    return LLMEnrichment(
        categories=categories,
        entities=entities,
        intent=raw.intent,
        region=region if _REGION.match(region) else "IN",
        valid_from=valid_from,
        valid_to=valid_to,
        summary=summary,
    )


class Enricher:
    def __init__(self, llm: LLMClient, embedder: Embedder, llm_attempts: int = 2) -> None:
        self._llm = llm
        self._embedder = embedder
        self._attempts = llm_attempts

    def _request(self, inp: EnrichmentInput) -> LLMRequest[LLMPostAnalysis]:
        return LLMRequest(
            task="enrich_post",
            schema=LLMPostAnalysis,
            system=ENRICHMENT_SYSTEM,
            user=enrichment_user(
                text=inp.text,
                post_type=inp.post_type.value if inp.post_type else None,
                author_display_name=inp.author_display_name,
                author_handle=inp.author_handle,
                author_description=inp.author_description,
                author_categories=[c for c in inp.author_categories if not is_occasion(c)],
                now=inp.now,
            ),
            tier=LLMTier.FAST,
            # Structured copy for the mock provider; real providers only see system/user.
            data={
                "text": inp.text,
                "post_type": inp.post_type.value if inp.post_type else None,
                "author_handle": inp.author_handle,
                "author_display_name": inp.author_display_name,
                "author_categories": list(inp.author_categories),
                "known_agent_names": inp.directory.all_phrases(),
                "now": inp.now.isoformat(),
            },
            max_tokens=2048,
        )

    def _try_llm(
        self, inp: EnrichmentInput
    ) -> tuple[LLMEnrichment | None, LLMModeration | None, int, str | None]:
        request = self._request(inp)
        reason: str | None = None
        for attempt in range(1, self._attempts + 1):
            try:
                raw = self._llm.complete(request)
                return sanitize(raw, inp, strict=True), raw.moderation, attempt, None
            except LLMRefusal as exc:
                return None, None, attempt, f"refused: {exc}"  # a retry won't change a refusal
            except (LLMError, InvalidEnrichment) as exc:
                reason = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("enrichment attempt %d/%d invalid: %s", attempt, self._attempts, reason)
        return None, None, self._attempts, reason

    def enrich(self, inp: EnrichmentInput) -> EnrichmentOutcome:
        data, moderation, attempts, reason = self._try_llm(inp)
        path = EnrichmentPath.LLM
        model: str | None = self._llm.model_for(LLMTier.FAST)
        if data is None:
            data = sanitize(rules_enrich(inp), inp, strict=False)
            path, model = EnrichmentPath.RULES_FALLBACK, None
            record_fallback("enrich_post", f"rules enricher ({reason})")
        source = "llm" if path is EnrichmentPath.LLM else "rules"
        data, added = with_author_context(data, inp.author_categories)
        sources = {c.name: source for c in data.categories}
        if added:
            sources[added] = AUTHOR_CONTEXT
        data, fixes = correct(data, inp.text, (inp.author_display_name, inp.author_handle))
        sources = {c.name: sources.get(c.name, CORRECTION_SOURCE) for c in data.categories}
        vector = self._embedder.embed([f"{inp.text}\n{data.summary}"])[0]
        return EnrichmentOutcome(
            data=data,
            path=path,
            model=model,
            llm_attempts=attempts,
            fallback_reason=reason,
            occasion=detect_occasion(data.entities),
            embedding=vector,
            embedding_model=self._embedder.name,
            category_sources=sources,
            moderation=moderation,
            corrections=tuple(f.as_dict() for f in fixes),
        )
