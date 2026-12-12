"""Deterministic keyword/regex enricher.

Used (1) as the fallback when the LLM fails, refuses or returns invalid output twice, and
(2) inside the mock LLM, so offline runs produce realistic enrichment. It reuses the taxonomy's
whole-word matcher (the "car"/"card" fix) and the server-side AgentDirectory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone

from app.enums import EntityType, Intent, PostType
from app.routing.entities import ORG_SUFFIXES, AgentDirectory
from app.routing.taxonomy import score_categories, whole_word_pattern
from app.schemas.post import CategoryScore, EntityRef, LLMEnrichment

IST = timezone(timedelta(hours=5, minutes=30))
MAX_CATEGORIES = 3


@dataclass(frozen=True)
class EnrichmentInput:
    text: str
    now: datetime
    post_type: PostType | None = None
    author_handle: str = ""
    author_display_name: str = ""
    author_description: str = ""
    author_categories: tuple[str, ...] = ()
    expires_at: datetime | None = None
    directory: AgentDirectory = field(default_factory=lambda: AgentDirectory([]))


# ---------- intent ----------

_INTENT_RULES: tuple[tuple[Intent, re.Pattern[str]], ...] = tuple(
    (intent, re.compile(p, re.IGNORECASE))
    for intent, p in (
        (Intent.REGULATORY_UPDATE, r"\b(rbi|sebi|irdai|trai|repo rate|regulator|circular|guidelines?)\b"),
        (Intent.OUTAGE_INCIDENT, r"\b(outage|downtime|service disruption|degraded|is down)\b"),
        (Intent.HIRING, r"\b(we'?re hiring|hiring|job openings?|careers)\b"),
        (Intent.OFFER_DISCOUNT, r"(\d+\s*%\s*off|\bcashback\b|\bdiscount|\bflat\s*₹|\bno-cost emi\b|"
                                r"\bsale\b|\bdeals?\b|\boffers?\b|\bfree delivery\b|\bcoupon)"),
        (Intent.PRODUCT_LAUNCH, r"\b(launch\w*|introduc\w+|unveil\w*|new\b.{0,40}\bplan)\b"),
        (Intent.MARKET_UPDATE, r"\b(prices?\b.{0,30}\b(up|down|unchanged|hike|cut)|market|index|"
                               r"sensex|nifty|inflation|gdp)\b"),
        (Intent.PARTNERSHIP_REQUEST, r"\b(partner(ship)?s? with|tie-?up|collaborat\w+|looking for partners)\b"),
    )
)  # fmt: skip

_TYPE_TO_INTENT = {
    PostType.OFFER: Intent.OFFER_DISCOUNT,
    PostType.ANNOUNCEMENT: Intent.ANNOUNCEMENT,
    PostType.MARKET_UPDATE: Intent.MARKET_UPDATE,
}


def detect_intent(text: str, post_type: PostType | None) -> Intent:
    for intent, pattern in _INTENT_RULES:
        if pattern.search(text):
            return intent
    return _TYPE_TO_INTENT.get(post_type, Intent.ANNOUNCEMENT) if post_type else Intent.ANNOUNCEMENT


# ---------- region ----------

_CITY_REGIONS: dict[str, str] = {
    "bengaluru": "IN-KA", "bangalore": "IN-KA", "mysuru": "IN-KA",
    "mumbai": "IN-MH", "pune": "IN-MH", "nagpur": "IN-MH", "maharashtra": "IN-MH",
    "delhi": "IN-DL", "new delhi": "IN-DL", "ncr": "IN-DL",
    "gurugram": "IN-HR", "gurgaon": "IN-HR", "noida": "IN-UP", "lucknow": "IN-UP",
    "chennai": "IN-TN", "coimbatore": "IN-TN", "tamil nadu": "IN-TN",
    "hyderabad": "IN-TG", "kolkata": "IN-WB", "ahmedabad": "IN-GJ", "surat": "IN-GJ",
    "jaipur": "IN-RJ", "kochi": "IN-KL", "kerala": "IN-KL", "chandigarh": "IN-CH",
}  # fmt: skip
_CITY_PATTERNS = [(whole_word_pattern(c, plural=False), r) for c, r in _CITY_REGIONS.items()]


def detect_region(text: str) -> str:
    """One state code if every place named is in the same state, else national ("IN")."""
    regions = {r for p, r in _CITY_PATTERNS if p.search(text)}
    return regions.pop() if len(regions) == 1 else "IN"


# ---------- dates ----------

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
)}  # fmt: skip
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_UNTIL = re.compile(
    rf"\b(?:till|until|through|thru|ends?|valid till|before|upto|up to)\s+(?:{_DAY}\s+{_MON}|{_MON}\s+{_DAY})",
    re.IGNORECASE,
)
_FROM = re.compile(
    rf"\b(?:from|starts?|starting|begins?)\s+(?:{_DAY}\s+{_MON}|{_MON}\s+{_DAY})", re.IGNORECASE
)


def _to_date(m: re.Match[str], now: datetime, end_of_day: bool) -> datetime | None:
    day_s, mon_s = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
    month = _MONTHS.get(mon_s.lower()[:3])
    if month is None:
        return None
    local_now = now.astimezone(IST)
    try:
        dt = datetime(local_now.year, month, int(day_s), tzinfo=IST)
    except ValueError:
        return None
    if dt.date() < local_now.date() - timedelta(days=1):
        dt = dt.replace(year=dt.year + 1)  # "till 5 Jan" written in December
    if end_of_day:
        dt = dt + timedelta(hours=23, minutes=59, seconds=59)
    return dt.astimezone(UTC)


def detect_validity(text: str, now: datetime) -> tuple[datetime | None, datetime | None]:
    m_to, m_from = _UNTIL.search(text), _FROM.search(text)
    valid_to = _to_date(m_to, now, end_of_day=True) if m_to else None
    valid_from = _to_date(m_from, now, end_of_day=False) if m_from else None
    if valid_from and valid_to and valid_to < valid_from:
        valid_from = None
    return valid_from, valid_to


# ---------- entities ----------

EVENTS = (
    "Diwali", "Dhanteras", "Navratri", "Durga Puja", "Dussehra", "Holi", "Eid", "Christmas",
    "New Year", "Onam", "Pongal", "Raksha Bandhan", "Ganesh Chaturthi", "IPL", "World Cup",
    "Big Billion Days", "Great Indian Festival", "Independence Day", "Republic Day",
    "Black Friday", "End of Season Sale",
)  # fmt: skip
PAYMENT_METHODS = (
    "UPI", "RuPay", "credit card", "debit card", "wallet", "BNPL", "net banking",
    "No-cost EMI", "EMI", "UPI Lite", "pay later",
)  # fmt: skip
_EVENT_PATTERNS = [(e, whole_word_pattern(e, plural=False)) for e in EVENTS]
# Longest first so "No-cost EMI" wins over "EMI" and "UPI Lite" over "UPI".
_PAYMENT_PATTERNS = sorted(
    ((p, whole_word_pattern(p)) for p in PAYMENT_METHODS), key=lambda t: -len(t[0])
)
_SUFFIX_ALT = "|".join(sorted((s.capitalize() for s in ORG_SUFFIXES), key=len, reverse=True))
_ORG_PHRASE = re.compile(rf"\b((?:[A-Z][A-Za-z&]+\s+){{1,3}}(?:{_SUFFIX_ALT}))\b")
_PRODUCT = re.compile(
    r"\b(?:[Ll]aunch(?:es|ed|ing)?|[Ii]ntroduc(?:es|ed|ing)|[Uu]nveil(?:s|ed|ing)?)\s+"
    r"(?:the\s+|our\s+)?(?:new\s+|all-new\s+)?([A-Z][\w-]*(?:\s+[A-Z0-9][\w-]*){0,3})"
)


def _overlaps(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < e and span[1] > s for s, e in taken)


def detect_entities(text: str, directory: AgentDirectory) -> list[EntityRef]:
    out: list[EntityRef] = []
    taken: list[tuple[int, int]] = []
    for hit in directory.find_in_text(text):
        out.append(
            EntityRef(name=hit.surface, type=EntityType.COMPANY, resolved_agent_id=hit.agent_id)
        )
        taken.append((hit.start, hit.end))
    for m in _ORG_PHRASE.finditer(text):  # unregistered companies like "Bajaj Finance"
        if not _overlaps(m.span(1), taken):
            out.append(EntityRef(name=m.group(1), type=EntityType.COMPANY))
            taken.append(m.span(1))
    for name, p in _PAYMENT_PATTERNS:
        for m in p.finditer(text):
            if not _overlaps(m.span(), taken):
                out.append(EntityRef(name=name, type=EntityType.PAYMENT_METHOD))
                taken.append(m.span())
    for name, p in _EVENT_PATTERNS:
        found = p.search(text)
        if found and not _overlaps(found.span(), taken):
            out.append(EntityRef(name=name, type=EntityType.EVENT))
            taken.append(found.span())
    for m in _PRODUCT.finditer(text):
        if not _overlaps(m.span(1), taken):
            out.append(EntityRef(name=m.group(1).strip(), type=EntityType.PRODUCT))
            taken.append(m.span(1))
    seen: set[tuple[str, EntityType]] = set()
    unique = []
    for e in out:
        key = (e.name.lower(), e.type)
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def detect_occasion(entities: list[EntityRef]) -> str | None:
    events = [e.name for e in entities if e.type is EntityType.EVENT]
    return events[0].lower().replace(" ", "_") if events else None


# ---------- festive_offers ----------

FESTIVE_CATEGORY = "festive_offers"
FESTIVE_CONFIDENCE = 0.8  # an explicit festival / sale-event name is a precise signal
_SPORTS_EVENTS = frozenset({"IPL", "World Cup"})  # occasions, but not festive/sale seasons
_FESTIVE_PATTERNS = [p for name, p in _EVENT_PATTERNS if name not in _SPORTS_EVENTS]
# Only commercial posts: "office closed for Diwali" or a "Diwali hiring drive" are not offers
# a partner can stack on.
_COMMERCIAL_INTENTS = frozenset(
    {Intent.OFFER_DISCOUNT, Intent.PRODUCT_LAUNCH, Intent.PARTNERSHIP_REQUEST}
)


def festive_event(entities: list[EntityRef]) -> str | None:
    """Name of the first festival / sale-event entity ("Diwali", "Big Billion Days"), if any."""
    for e in entities:
        if e.type is EntityType.EVENT and any(p.search(e.name) for p in _FESTIVE_PATTERNS):
            return e.name
    return None


def add_festive_category(
    categories: list[CategoryScore], entities: list[EntityRef], intent: Intent | None
) -> list[CategoryScore]:
    """Add `festive_offers` when the post is tied to a festival or sale event.

    It is added on top of the (max 3) topical categories rather than displacing one: "food
    delivery offer on Diwali" is both food_delivery and festive_offers.
    """
    if intent not in _COMMERCIAL_INTENTS or festive_event(entities) is None:
        return categories
    if any(c.name == FESTIVE_CATEGORY for c in categories):
        return [
            CategoryScore(name=c.name, confidence=max(c.confidence, FESTIVE_CONFIDENCE))
            if c.name == FESTIVE_CATEGORY
            else c
            for c in categories
        ]
    return [*categories, CategoryScore(name=FESTIVE_CATEGORY, confidence=FESTIVE_CONFIDENCE)]


# ---------- categories + summary ----------


def detect_categories(
    text: str, author_categories: tuple[str, ...], author_name: str | None = None
) -> list[CategoryScore]:
    if author_name:
        # The author's own brand says nothing about the post ("HDFC Bank" -> banking,
        # "Bajaj Finance" -> lending); only the rest of the text should pick categories.
        text = re.sub(re.escape(author_name), " ", text, flags=re.IGNORECASE)
    scored = score_categories(text)[:MAX_CATEGORIES]
    cats = [CategoryScore(name=c, confidence=0.9 if hits >= 2 else 0.7) for c, hits in scored]
    if not cats and author_categories:
        # Nothing in the text; the author's own business is the best prior ("5% off today").
        cats = [CategoryScore(name=author_categories[0], confidence=0.5)]
    return cats


def make_summary(inp: EnrichmentInput, intent: Intent) -> str:
    first = re.split(r"(?<=[.!?])\s", " ".join(inp.text.split()), maxsplit=1)[0]
    who = inp.author_display_name or (f"@{inp.author_handle}" if inp.author_handle else "Agent")
    label = intent.value.replace("_", " ")
    return f"{who} ({label}): {first}"[:300]


def rules_enrich(inp: EnrichmentInput) -> LLMEnrichment:
    """Full deterministic enrichment in the same shape the LLM returns."""
    intent = detect_intent(inp.text, inp.post_type)
    valid_from, valid_to = detect_validity(inp.text, inp.now)
    return LLMEnrichment(
        categories=detect_categories(inp.text, inp.author_categories, inp.author_display_name),
        entities=detect_entities(inp.text, inp.directory),
        intent=intent,
        region=detect_region(inp.text),
        valid_from=valid_from,
        valid_to=inp.expires_at or valid_to,
        summary=make_summary(inp, intent),
    )
