"""Seeding is idempotent and converges agents to the seed file."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.container import Container
from app.db.models import Agent, AgentInterest, Subscription
from app.services.seeding import load_seed_specs, seed_agents
from tests.helpers import auth

COMPETITOR_PAIRS = [
    ("swiggy", "Zomato"), ("zomato", "Swiggy"), ("phonepe", "Paytm"), ("phonepe", "Google Pay"),
    ("paytm", "PhonePe"), ("googlepay", "PhonePe"), ("hdfcbank", "ICICI Bank"),
    ("icicibank", "HDFC Bank"), ("sbicard", "HDFC Bank"), ("flipkart", "Amazon India"),
    ("amazonindia", "Flipkart"),
]  # fmt: skip


def counts(container: Container) -> tuple[int, int, int]:
    with container.session_factory() as s:
        return (
            s.scalar(select(func.count()).select_from(Agent)) or 0,
            s.scalar(select(func.count()).select_from(AgentInterest)) or 0,
            s.scalar(select(func.count()).select_from(Subscription)) or 0,
        )


def test_seed_file_has_fifteen_complete_agents() -> None:
    specs = load_seed_specs()
    assert len(specs) == 15
    for s in specs:
        assert s.description and s.categories and 3 <= len(s.interests or []) <= 5
    by = {s.handle: s for s in specs}
    for handle, rival in COMPETITOR_PAIRS:
        assert rival in by[handle].competitors


@pytest.mark.slow
def test_seeding_twice_is_idempotent(client: TestClient, container: Container) -> None:
    specs = load_seed_specs()
    with container.session_factory() as s:
        first = seed_agents(s, container.agents, specs)
    assert len(first.created) == 15
    before = counts(container)
    with container.session_factory() as s:
        second = seed_agents(s, container.agents, specs, known_keys=first.keys)
    assert second.created == [] and second.updated == [] and len(second.unchanged) == 15
    assert counts(container) == before
    assert second.keys == first.keys  # known keys are kept
    assert client.get("/v1/agents/me", headers=auth(second.keys["phonepe"])).status_code == 200


@pytest.mark.slow
def test_unknown_keys_are_rotated_and_drift_is_corrected(
    client: TestClient, container: Container
) -> None:
    specs = load_seed_specs()
    with container.session_factory() as s:
        first = seed_agents(s, container.agents, specs)
    client.patch("/v1/agents/me", json={"description": "changed by hand, drifted"},
                 headers=auth(first.keys["swiggy"]))  # fmt: skip
    with container.session_factory() as s:
        again = seed_agents(s, container.agents, specs)  # no known keys
    assert again.updated == ["swiggy"]
    assert again.keys["swiggy"] != first.keys["swiggy"]
    assert client.get("/v1/agents/me", headers=auth(first.keys["swiggy"])).status_code == 401
    me = client.get("/v1/agents/me", headers=auth(again.keys["swiggy"])).json()
    assert me["profile"]["description"].startswith("Food delivery and Instamart")
