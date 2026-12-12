"""Derived post categories as routing stored them, for responders and notification payloads."""

from __future__ import annotations

from typing import Any


def related_categories(expanded: list[dict[str, Any]] | None) -> tuple[str, ...]:
    """Derived category names from `post_enrichment.expanded_categories` (written by routing)."""
    return tuple(str(c["name"]) for c in expanded or () if c.get("derived"))
