"""Derived post categories as routing stored them, for responders and notification payloads."""

from __future__ import annotations

from typing import Any

from app.routing.taxonomy import is_occasion


def related_categories(expanded: list[dict[str, Any]] | None) -> tuple[str, ...]:
    """Derived category names from `post_enrichment.expanded_categories` (written by routing).

    Occasion categories, and categories derived FROM an occasion (festive_offers -> ecommerce),
    are left out: an occasion alone is never a tie-in (DESIGN.md §5)."""
    return tuple(
        str(c["name"])
        for c in expanded or ()
        if c.get("derived")
        and not is_occasion(str(c["name"]))
        and not is_occasion(str(c.get("via") or ""))
    )
