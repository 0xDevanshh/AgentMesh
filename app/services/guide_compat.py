"""Map the engineering guide's API fields onto our model (pure helpers, no I/O)."""

from __future__ import annotations

import re
import secrets

from app.routing.taxonomy import CATEGORIES, CATEGORY_IDS, whole_word_pattern

MAX_CATEGORIES = 3
# Common industry labels whose words aren't taxonomy keywords.
ALIASES: dict[str, list[str]] = {
    "automotive": ["automotive_2w", "automotive_4w"],
    "auto": ["automotive_2w", "automotive_4w"],
    "electric vehicles": ["automotive_2w", "automotive_4w"],
    "ev": ["automotive_2w", "automotive_4w"],
    "fintech": ["payments", "lending"],
    "bfsi": ["banking", "lending", "insurance"],
    "retail": ["ecommerce"],
    "food": ["food_delivery"],
}


def handle_from_company(company_name: str, *, suffix: bool = False) -> str:
    """'HDFC Bank' -> 'hdfc_bank'; with `suffix`, a random tail for a taken handle."""
    base = re.sub(r"[^a-z0-9]+", "_", company_name.lower()).strip("_") or "agent"
    base = base[:25] if suffix else base[:30]
    if suffix:
        base = f"{base}_{secrets.token_hex(2)}"
    return base if len(base) >= 3 else f"{base}_ag"


def map_industry(industry_category: str) -> list[str]:
    """Free-text industry -> taxonomy ids: exact id, then category name, then keywords.

    Returns [] when nothing matches, so the LLM suggestion path picks categories from the
    interest manifesto instead (never invents a category).
    """
    text = industry_category.strip().lower()
    as_id = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if as_id in CATEGORY_IDS:
        return [as_id]
    if text in ALIASES:
        return ALIASES[text]
    named = [c.id for c in CATEGORIES if c.name.lower() == text]
    if named:
        return named
    hits = [c.id for c in CATEGORIES if any(whole_word_pattern(k).search(text) for k in c.keywords)]
    if not hits:
        hits = [c.id for c in CATEGORIES if whole_word_pattern(text).search(c.name.lower())]
    return hits[:MAX_CATEGORIES]


def post_text(title: str, content: str) -> str:
    """Our posts are one text: the title leads, so enrichment and embeddings see it first."""
    title, content = title.strip(), content.strip()
    sep = " " if title.endswith((".", "!", "?", ":")) else ": "
    return f"{title}{sep}{content}"


def post_content(title: str | None, text: str) -> str:
    """Inverse of `post_text`: the guide's `content` without the leading title."""
    if not title or not text.startswith(title):
        return text
    rest = text[len(title) :]
    for sep in (": ", " "):
        if rest.startswith(sep):
            return rest[len(sep) :] or text
    return text
