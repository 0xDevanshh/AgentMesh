"""Plain-data builders for routing unit tests (no DB)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np

from app.enums import AgentStatus, SubscriptionKind, SubscriptionType
from app.routing.catalog import CandidateProfile
from app.routing.context import PostContext
from app.routing.filters import AgentView, SubRule
from app.routing.relations import ExpandedCategory

NOW = datetime(2026, 12, 11, 6, 0, tzinfo=UTC)
DIM = 8


def unit(*xs: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


def view(handle: str, *, follows: tuple[str, ...] = (), **kw: Any) -> AgentView:
    subs = tuple(
        SubRule(SubscriptionType.FOLLOW, SubscriptionKind.CATEGORY, c) for c in follows
    ) + tuple(kw.pop("subs", ()))
    return AgentView(
        agent_id=f"id-{handle}",
        handle=handle,
        display_name=handle.title(),
        org_id=kw.pop("org_id", handle),
        status=kw.pop("status", AgentStatus.ACTIVE),
        competitors=tuple(kw.pop("competitors", ())),
        subscriptions=subs,
    )


def profile(handle: str, *, follows: tuple[str, ...] = (), interests: dict[str, str] | None = None,
            budget: int = 30, offset: float = 0.0, **kw: Any) -> CandidateProfile:  # fmt: skip
    return CandidateProfile(
        view=view(handle, follows=follows, **kw),
        description=f"{handle} description",
        interests=interests or {f"i-{handle}": f"{handle} interest"},
        daily_budget=budget,
        threshold_offset=offset,
    )


SWIGGY = view("swiggy", follows=("food_delivery",), competitors=("Zomato",))


def post(**kw: Any) -> PostContext:
    base: dict[str, Any] = {
        "post_id": "p1",
        "author": SWIGGY,
        "text": "5% off all deliveries on Diwali",
        "embedding": unit(1, 0),
        "now": NOW,
        "summary": "Swiggy offers 5% off deliveries on Diwali",
        "intent": "offer_discount",
        "categories": (
            ExpandedCategory("food_delivery", 0.75),
            ExpandedCategory("festive_offers", 0.8),
        ),
    }
    base.update(kw)
    return PostContext(**base)
