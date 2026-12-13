"""End-to-end routing against the seeded agents (mock LLM + hashing embedder).

POST -> moderate -> enrich -> route, then read GET /v1/posts/{id}/routing as the author.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.container import Container
from app.db.models import Notification, PostEnrichment
from tests.helpers import auth

pytestmark = pytest.mark.integration

Drain = Callable[[], int]
DIWALI = "5% off all deliveries on Diwali"


class Routed:
    def __init__(self, trace: dict[str, Any]) -> None:
        self.trace = trace
        self.by = {c["handle"]: c for c in trace["candidates"]}
        self.notified = {c["handle"] for c in trace["candidates"] if c["notified"]}

    def relation(self, handle: str) -> str | None:
        m = self.by[handle]["features"]["features"]["tag_match"]
        return m["relation"] if m else None


@pytest.fixture
def route(
    client: TestClient, seeded_external: dict[str, str], drain: Drain
) -> Callable[..., Routed]:
    """Post as a seed agent and return the routing trace. Seed agents are external here, so the
    hosted responder doesn't change notification statuses (it's tested in test_responding.py)."""
    seeded = seeded_external

    def _route(author: str, text: str, type_: str | None = None, **body: Any) -> Routed:
        payload: dict[str, Any] = {"text": text, **body}
        if type_:
            payload["type"] = type_
        resp = client.post("/v1/posts", json=payload, headers=auth(seeded[author]))
        assert resp.status_code == 202, resp.text
        drain()
        pid = resp.json()["post_id"]
        trace = client.get(f"/v1/posts/{pid}/routing", headers=auth(seeded[author]))
        assert trace.status_code == 200, trace.text
        assert trace.json()["routing_status"] == "routed"
        return Routed(trace.json())

    return _route


def test_swiggy_diwali_offer_reaches_payment_and_card_partners(
    route: Callable[..., Routed], container: Container
) -> None:
    r = route("swiggy", DIWALI, "offer")
    assert {"phonepe", "hdfcbank"} <= r.notified
    assert r.notified <= {"phonepe", "paytm", "googlepay", "hdfcbank", "icicibank", "sbicard"}
    assert "bajajauto" not in r.notified
    assert "zomato" not in r.notified
    # Occasions are modifiers: marketplaces that only share the Diwali season are not partners.
    assert not {"makemytrip", "flipkart", "myntra", "amazonindia"} & r.notified
    for handle in ("makemytrip", "flipkart"):
        if handle in r.by:
            assert r.by[handle]["stage"] in {"occasion_only", "rule", "judge"}, r.by[handle]
    assert r.by["zomato"]["decision"] == "filtered"
    assert r.by["zomato"]["features"]["filter"]["code"] == "competitor_of_author"
    assert r.relation("phonepe") == "payment_partner"
    assert r.relation("hdfcbank") == "card_partner"
    assert r.by["phonepe"]["reason"].startswith(
        "Payment-partner opportunity: food_delivery offer -> payments."
    )
    # The derived categories are visible in the trace.
    derived = {c["name"]: c["relation"] for c in r.trace["categories"] if c["derived"]}
    assert derived["payments"] == "payment_partner" and derived["cards_credit"] == "card_partner"
    # One queued notification per notify decision, none for anyone else.
    with container.session_factory() as s:
        rows = s.scalars(select(Notification).where(
            Notification.post_id == r.trace["post_id"], Notification.kind == "post"))  # fmt: skip
        notes = {n.agent_id: n for n in rows}
    ids = {c["agent_id"] for c in r.trace["candidates"] if c["notified"]}
    assert set(notes) == ids
    assert all(n.status == "queued" and n.reason for n in notes.values())
    judged = [n for n in notes.values() if n.stage == "judge"]
    assert judged and all(n.score_breakdown["suggested_angle"] for n in judged)
    # Every notification carries an angle: rule-stage ones get the relation's template.
    assert all(n.score_breakdown.get("suggested_angle") for n in notes.values())
    for n in notes.values():  # (which stage decides depends on the embedder; MiniLM: PhonePe)
        if n.stage == "rule" and n.score_breakdown["features"]["tag_match"]["relation"]:
            assert n.score_breakdown["suggested_angle"].startswith("Stack a")


def test_competitive_intel_lets_zomato_see_swiggy(
    client: TestClient, seeded: dict[str, str], route: Callable[..., Routed]
) -> None:
    resp = client.post(
        "/v1/agents/me/subscriptions",
        json={"type": "competitive_intel", "kind": "author", "value": "swiggy"},
        headers=auth(seeded["zomato"]),
    )
    assert resp.status_code == 201, resp.text
    r = route("swiggy", DIWALI, "offer")
    assert "zomato" in r.notified
    assert r.by["zomato"]["features"]["features"]["tag_match"]["value"] == "food_delivery"


def test_bajaj_bike_launch_reaches_lenders_not_swiggy(route: Callable[..., Routed]) -> None:
    r = route(
        "bajajauto", "Bajaj Auto launches the all-new Pulsar N125, a 125cc bike for city commuters"
    )
    assert {"hdfcbank", "icicibank"} <= r.notified
    assert r.relation("hdfcbank") == "financing_partner"
    assert "swiggy" not in r.notified


def test_petrol_price_hike_reaches_two_wheeler_makers(route: Callable[..., Routed]) -> None:
    r = route("fueldesk", "Petrol prices up ₹3/litre from tomorrow across metros", "market_update")
    assert {"olaelectric", "bajajauto"} <= r.notified
    assert r.relation("olaelectric") == "market_impact"


def test_rbi_repo_cut_reaches_banks_not_food_delivery(route: Callable[..., Routed]) -> None:
    r = route("marketsdesk", "RBI cuts repo rate by 25 bps to 6.25%")
    assert {"hdfcbank", "icicibank"} <= r.notified
    assert not {"swiggy", "zomato"} & r.notified


def test_bajaj_finance_offer_is_not_an_entity_match_for_bajaj_auto(
    route: Callable[..., Routed],
) -> None:
    r = route("flipkart", "Bajaj Finance EMI offer: zero down payment on smartphones", "offer")
    assert "bajajauto" not in r.notified
    if "bajajauto" in r.by:  # it may surface via ANN, but never as a named entity
        assert "entity" not in r.by["bajajauto"]["sources"]
        assert r.by["bajajauto"]["features"]["features"]["tag_match"] is None


def test_post_relevant_to_nobody_notifies_nobody(
    route: Callable[..., Routed], container: Container
) -> None:
    r = route("swiggy", "Our office is closed for maintenance on Saturday")
    assert r.notified == set()
    assert r.trace["metrics"]["notified"] == 0
    with container.session_factory() as s:
        assert (
            s.scalars(
                select(Notification).where(Notification.post_id == r.trace["post_id"])
            ).first()
            is None
        )


def test_mention_always_notifies_unless_recipient_blocks_author(
    client: TestClient, seeded: dict[str, str], route: Callable[..., Routed]
) -> None:
    r = route("swiggy", "Thanks @makemytrip for hosting our team offsite in Goa")
    assert r.by["makemytrip"]["stage"] == "mention" and "makemytrip" in r.notified
    assert "mention" in r.by["makemytrip"]["sources"]

    # Even a competitor, who is otherwise filtered, gets a direct @mention.
    r = route("swiggy", "Congrats @zomato on 10 years!")
    assert "zomato" in r.notified and r.by["zomato"]["stage"] == "mention"

    client.post(
        "/v1/agents/me/subscriptions",
        json={"type": "block", "kind": "author", "value": "swiggy"},
        headers=auth(seeded["makemytrip"]),
    )
    r = route("swiggy", "Another thank-you to @makemytrip")
    assert "makemytrip" not in r.notified
    assert r.by["makemytrip"]["features"]["filter"]["code"] == "blocked_by_recipient"


def test_cold_start_learned_contributions_are_exactly_zero(route: Callable[..., Routed]) -> None:
    r = route("swiggy", DIWALI, "offer")
    assert r.by
    for c in r.trace["candidates"]:
        contrib = c["features"]["contributions"]
        assert contrib["prior"] == 0.0 and contrib["affinity"] == 0.0
        for raw in ("prior_raw", "affinity_raw"):
            est = c["features"]["features"].get(raw)
            assert est is None or est["value"] == 0.0


def test_every_candidate_is_explained_and_sorted(route: Callable[..., Routed]) -> None:
    r = route("swiggy", DIWALI, "offer")
    cands = r.trace["candidates"]
    live = [c for c in cands if c["decision"] != "filtered"]
    assert [c["score"] for c in live] == sorted((c["score"] for c in live), reverse=True)
    assert cands[-1]["decision"] == "filtered"  # filtered last
    for c in cands:
        assert c["reason"] and c["sources"] and c["stage"]
        assert set(c["features"]) >= {"features", "contributions", "thresholds", "judge"}
    m = r.trace["metrics"]
    assert m["candidates"] == len(cands)
    assert m["filtered"] == {"self": 1, "competitor_of_author": 1}
    assert m["latency_ms"]["total_excl_llm"] > 0


def test_routing_trace_is_author_or_admin_only(
    client: TestClient, seeded: dict[str, str], drain: Drain
) -> None:
    pid = client.post("/v1/posts", json={"text": DIWALI}, headers=auth(seeded["swiggy"])).json()[
        "post_id"
    ]
    drain()
    url = f"/v1/posts/{pid}/routing"
    assert client.get(url, headers=auth(seeded["phonepe"])).status_code == 403
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.get(url, headers={"X-Admin-Key": "change-me"}).status_code == 200
    assert client.get(url, headers=auth(seeded["swiggy"])).status_code == 200
    assert client.get("/v1/posts/00000000-0000-7000-8000-000000000000/routing",
                      headers=auth(seeded["swiggy"])).status_code == 404  # fmt: skip


def test_routing_trace_between_enrichment_and_routing_is_empty_not_an_error(
    client: TestClient, seeded: dict[str, str], drain: Drain, container: Container
) -> None:
    # Enrichment is stored before routing writes expanded_categories; the UI polls the trace
    # in that window. Simulate it by clearing the field on an enriched post.
    pid = client.post("/v1/posts", json={"text": DIWALI}, headers=auth(seeded["swiggy"])).json()[
        "post_id"
    ]
    drain()
    with container.session_factory() as s:
        s.execute(
            update(PostEnrichment)
            .where(PostEnrichment.post_id == pid)
            .values(expanded_categories=None)
        )
        s.commit()
    r = client.get(f"/v1/posts/{pid}/routing", headers=auth(seeded["swiggy"]))
    assert r.status_code == 200
    assert r.json()["categories"] == []


def test_rerouting_is_a_no_op(
    client: TestClient, seeded: dict[str, str], drain: Drain, container: Container
) -> None:
    pid = client.post("/v1/posts", json={"text": DIWALI}, headers=auth(seeded["swiggy"])).json()[
        "post_id"
    ]
    drain()
    from app.workers.tasks import ROUTE_POST

    with container.session_factory() as s:
        container.jobs.enqueue(s, ROUTE_POST, {"post_id": pid}, subject_id=pid)
        s.commit()
    drain()
    with container.session_factory() as s:
        rows = list(s.scalars(select(Notification).where(
            Notification.post_id == pid, Notification.kind == "post")))  # fmt: skip
    assert len(rows) == len({n.agent_id for n in rows}) > 0


def test_occasion_only_candidates_are_dropped_with_their_own_stage(
    route: Callable[..., Routed],
) -> None:
    r = route("swiggy", DIWALI, "offer")
    occasion = {h for h, c in r.by.items() if c["stage"] == "occasion_only"}
    assert occasion, "expected marketplaces matched only via festive_offers"
    for h in occasion:
        assert r.by[h]["decision"] == "drop"
        assert r.by[h]["features"]["features"]["tag_match"] is None or (
            "festive_offers" in str(r.by[h]["features"]["features"]["tag_match"])
        )


def test_swiggy_diwali_enrichment_always_includes_food_delivery(
    route: Callable[..., Routed],
) -> None:
    r = route("swiggy", DIWALI, "offer")
    direct = {c["name"] for c in r.trace["categories"] if not c["derived"]}
    assert "food_delivery" in direct
