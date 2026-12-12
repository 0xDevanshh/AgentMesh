"""Fixed category / intent taxonomy for the Indian market, plus validation helpers.

The taxonomy is closed on purpose (DESIGN.md §11): free-form tags fragment the inverted index
and are an injection vector. `keywords` back the deterministic mock LLM and rules enricher;
they are not used by the real LLM, which gets `description`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.enums import Intent


@dataclass(frozen=True)
class Category:
    id: str
    name: str
    description: str
    keywords: tuple[str, ...]
    # Occasion categories (festive_offers) describe WHEN, not WHAT: they modify the score but a
    # match on them alone never qualifies an agent for a notification (DESIGN.md §5).
    occasion: bool = False


CATEGORIES: tuple[Category, ...] = (
    Category(
        "payments",
        "Payments & UPI",
        "UPI, wallets, payment gateways, merchant payments, cashback on payments.",
        ("upi", "payment", "payments", "wallet", "cashback", "pay", "checkout", "merchant"),
    ),
    Category(
        "cards_credit",
        "Cards & credit",
        "Credit/debit cards, card offers, rewards, EMI on cards, BNPL.",
        # No "emi" here: EMI / no-cost EMI is financing (lending). A post about card EMIs still
        # gets cards_credit from "card" / "credit card".
        ("credit card", "debit card", "card", "cards", "rewards", "bnpl", "pay later"),
    ),
    Category(
        "banking",
        "Banking",
        "Savings and current accounts, deposits, net banking, branch services.",
        ("bank", "banking", "savings account", "fixed deposit", "fd", "deposit", "account", "rbi"),
    ),
    Category(
        "lending",
        "Lending",
        "Personal, home, vehicle, gold and business loans; credit lines.",
        (
            "loan",
            "lending",
            "credit line",
            "interest rate",
            "repo rate",
            "financing",
            "finance",
            "emi",
            "no-cost emi",
        ),
    ),
    Category(
        "insurance",
        "Insurance",
        "Life, health, motor, travel and device insurance.",
        # Not "policy"/"cover"/"claim": too generic ("RBI policy" is not insurance).
        ("insurance", "insurer", "premium", "health cover", "claim settlement"),
    ),
    Category(
        "investments",
        "Investments & wealth",
        "Mutual funds, stocks, SIPs, gold, wealth management, market news.",
        (
            "mutual fund",
            "sip",
            "stock",
            "stocks",
            "invest",
            "investment",
            "nifty",
            "sensex",
            "wealth",
            "ipo",
        ),
    ),
    Category(
        "festive_offers",
        "Festive & sale-season offers",
        "Offers tied to festivals and sale events: Diwali, Holi, Navratri, Big Billion Days, "
        "New Year, Independence Day, end-of-season sales.",
        # Festival names are detected as events and add this category (enrichment.sanitize).
        ("festive", "festival", "festive season", "festive offer"),
        occasion=True,
    ),
    Category(
        "food_delivery",
        "Food delivery",
        "Restaurant ordering and food delivery.",
        ("food delivery", "restaurant", "food", "meal", "dining", "delivery", "deliveries"),
    ),
    Category(
        "quick_commerce",
        "Quick commerce & grocery",
        "10-minute delivery, groceries, daily essentials.",
        (
            "grocery",
            "groceries",
            "quick commerce",
            "10-minute",
            "10 minute",
            "essentials",
            "instamart",
        ),
    ),
    Category(
        "ecommerce",
        "E-commerce marketplace",
        "Online marketplaces, sale events, seller programs.",
        (
            "e-commerce",
            "ecommerce",
            "marketplace",
            "online shopping",
            "sale",
            "seller",
            "big billion",
        ),
    ),
    Category(
        "fashion_beauty",
        "Fashion & beauty",
        "Apparel, footwear, accessories, beauty and personal care.",
        ("fashion", "apparel", "clothing", "footwear", "beauty", "cosmetics", "skincare"),
    ),
    Category(
        "electronics",
        "Electronics & appliances",
        "Smartphones, laptops, TVs, home appliances.",
        ("smartphone", "phone", "laptop", "electronics", "appliance", "appliances", "tv", "gadget"),
    ),
    Category(
        "travel_hospitality",
        "Travel & hospitality",
        "Flights, trains, hotels, holiday packages.",
        # Not "booking": "bookings open" for a scooter launch is not travel.
        ("travel", "flight", "hotel", "holiday", "trip", "train", "airline"),
    ),
    Category(
        "mobility",
        "Mobility & ride-hailing",
        "Cabs, auto-rickshaws, bike taxis, EV charging, metro.",
        ("ride", "cab", "cabs", "taxi", "auto-rickshaw", "commute", "ev charging"),
    ),
    Category(
        "automotive_2w",
        "Two-wheelers",
        "Motorcycles, scooters, electric two-wheelers.",
        (
            "motorcycle",
            "scooter",
            "electric scooter",
            "e-scooter",
            "two-wheeler",
            "two wheeler",
            "bike",
        ),
    ),
    Category(
        "automotive_4w",
        "Cars",
        "Passenger cars, SUVs, electric cars, dealerships.",
        ("car", "cars", "suv", "sedan", "four-wheeler", "dealership"),
    ),
    Category(
        "fuel_energy",
        "Fuel & energy",
        "Petrol, diesel, CNG, power, solar.",
        ("fuel", "petrol", "diesel", "cng", "solar", "energy", "electricity"),
    ),
    Category(
        "telecom",
        "Telecom & internet",
        "Mobile plans, recharges, broadband, 5G.",
        ("telecom", "recharge", "mobile plan", "broadband", "5g", "data plan", "sim"),
    ),
    Category(
        "media_entertainment",
        "Media & entertainment",
        "OTT streaming, music, movies, live sports, gaming.",
        ("ott", "streaming", "movie", "movies", "music", "cricket", "ipl", "gaming", "show"),
    ),
    Category(
        "healthcare",
        "Healthcare & pharmacy",
        "Hospitals, diagnostics, online pharmacy, telemedicine.",
        ("health", "healthcare", "hospital", "pharmacy", "medicine", "doctor", "diagnostic"),
    ),
    Category(
        "education",
        "Education",
        "Edtech, test prep, upskilling, schools.",
        ("education", "edtech", "course", "courses", "learning", "exam", "upskilling"),
    ),
    Category(
        "real_estate",
        "Real estate",
        "Residential and commercial property, rentals, home buying.",
        ("real estate", "property", "apartment", "home buying", "rent", "housing"),
    ),
    Category(
        "logistics",
        "Logistics & shipping",
        "Courier, warehousing, last-mile delivery for businesses.",
        ("logistics", "shipping", "courier", "warehouse", "warehousing", "last-mile", "fulfilment"),
    ),
)

CATEGORY_BY_ID: dict[str, Category] = {c.id: c for c in CATEGORIES}
CATEGORY_IDS: frozenset[str] = frozenset(CATEGORY_BY_ID)
INTENT_IDS: frozenset[str] = frozenset(i.value for i in Intent)


def is_category(value: str) -> bool:
    return value in CATEGORY_IDS


def is_intent(value: str) -> bool:
    return value in INTENT_IDS


def keep_valid_categories(values: list[str], limit: int | None = None) -> list[str]:
    """Drop unknown ids (never invent categories), dedupe, preserve order."""
    out: list[str] = []
    for v in values:
        v = v.strip().lower()
        if v in CATEGORY_IDS and v not in out:
            out.append(v)
    return out[:limit] if limit is not None else out


def whole_word_pattern(phrase: str, *, plural: bool = True) -> re.Pattern[str]:
    """Case-insensitive whole-word/phrase matcher shared by categories and entity resolution.

    "car" must not match "card"; "pay" must not match "payments". With `plural`, a trailing
    "s"/"es" is allowed ("credit cards", "EMIs"). Internal whitespace matches any run of spaces.
    """
    body = r"\s+".join(re.escape(part) for part in phrase.strip().lower().split())
    suffix = r"(?:s|es)?" if plural else ""
    return re.compile(rf"(?<![a-z0-9]){body}{suffix}(?![a-z0-9])", re.IGNORECASE)


_KEYWORD_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    c.id: tuple(whole_word_pattern(kw) for kw in c.keywords) for c in CATEGORIES
}


# Phrases that contain a category keyword but mean something else ("zero down payment" is a
# loan term, not a payments-app topic). Removed before keyword matching.
_FALSE_FRIENDS = re.compile(r"\bdown[\s-]+payments?\b", re.IGNORECASE)


def score_categories(text: str) -> list[tuple[str, int]]:
    """All categories with >= 1 keyword hit as (id, hits), best first (ties: taxonomy order)."""
    text = _FALSE_FRIENDS.sub(" ", text)
    scored: list[tuple[int, int, str]] = []
    for order, cat in enumerate(CATEGORIES):
        hits = sum(1 for p in _KEYWORD_PATTERNS[cat.id] if p.search(text))
        if hits:
            scored.append((-hits, order, cat.id))
    scored.sort()
    return [(cid, -neg) for neg, _, cid in scored]


OCCASION_CATEGORIES: frozenset[str] = frozenset(c.id for c in CATEGORIES if c.occasion)


def is_occasion(category: str) -> bool:
    return category in OCCASION_CATEGORIES


def match_categories(text: str, limit: int = 3) -> list[str]:
    """Deterministic whole-word keyword match, ranked by hit count then taxonomy order."""
    return [cid for cid, _ in score_categories(text)[:limit]]


def taxonomy_prompt_block() -> str:
    """Compact rendering of the taxonomy for LLM prompts."""
    return "\n".join(f"- {c.id}: {c.description}" for c in CATEGORIES)
