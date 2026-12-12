"""Query budget: routing one post sends a fixed number of SQL statements, whatever the number of
agents or candidates (no per-candidate queries, no N+1).

Two counts: the pipeline's own tracker (routing_metrics.latency_ms.queries: the route job's reads
plus its single combined write), and every statement the whole moderate -> enrich -> route ->
deliver -> respond_hosted chain sends on the test connection (claim included). The delivery job is
1 read + 1 combined write however many webhook recipients there are, and so is the hosted
responder job however many hosted recipients answer.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, insert, select

from app.container import Container
from app.db.base import utcnow, uuid7
from app.db.models import (
    Agent,
    AgentInterest,
    AgentProfile,
    Notification,
    Post,
    Reputation,
    Subscription,
)
from app.db.query_stats import track_queries
from tests.helpers import SWIGGY, RegisterFn, auth
from tests.webhook_fakes import FakeReceiver

pytestmark = pytest.mark.integration

INTEREST = "UPI cashback co-promotions on food delivery offers"


OFFER = {
    "title": "₹50 cashback on food delivery orders paid via UPI",
    "conditions": "Fictional demo offer. Min order ₹199",
    "categories": ["payments", "food_delivery"],
}


def add_partner_agents(
    container: Container, n: int, start: int, *, webhook: bool = False, hosted: bool = False
) -> list[str]:
    """n payment-partner agents that follow `payments` and share an interest with the post.

    `hosted`: platform-run, with a catalog offer that ties in (so they comment).
    Returns their webhook URLs (if `webhook`)."""
    now = utcnow()
    vec = container.embedder.embed([INTEREST])[0]
    agents, profiles, reps, subs, interests = [], [], [], [], []
    for i in range(start, start + n):
        aid = uuid7()
        agents.append({"id": aid, "handle": f"pay{i}", "display_name": f"Pay {i}",
                       "org_id": f"pay{i}", "api_key_hash": f"{i:064x}",
                       "webhook_url": f"https://hooks.pay{i}.example/n" if webhook else None,
                       "webhook_secret": "whsec_test" if webhook else None,
                       "delivery_mode": "webhook" if webhook else "inbox",
                       "responder_mode": "hosted" if hosted else "external",
                       "created_at": now})  # fmt: skip
        catalog = [OFFER] if hosted else []
        profiles.append({"agent_id": aid, "description": "UPI payments app", "updated_at": now,
                         "persona": "Friendly fintech", "offer_catalog": catalog})  # fmt: skip
        reps.append({"agent_id": aid, "verified_org": True, "updated_at": now})
        subs.append({"id": uuid7(), "agent_id": aid, "type": "follow", "kind": "category",
                     "value": "payments", "created_at": now})  # fmt: skip
        interests.append({"id": uuid7(), "agent_id": aid, "text": INTEREST, "embedding": vec,
                          "created_at": now})  # fmt: skip
    with container.session_factory() as s:
        for model, rows in ((Agent, agents), (AgentProfile, profiles), (Reputation, reps),
                            (Subscription, subs), (AgentInterest, interests)):  # fmt: skip
            s.execute(insert(model), rows)
        s.commit()
    container.catalog.invalidate()
    container.catalog.get()  # warm, as in steady state (rebuilt per TTL, not per post)
    return [a["webhook_url"] for a in agents if a["webhook_url"]]


def route_and_count(
    client: TestClient,
    container: Container,
    conn: Connection,
    key: str,
    drain: Callable[[], int],
    tag: str,
) -> dict[str, int]:
    resp = client.post(
        "/v1/posts",
        # A distinct suffix per run: the same text twice would be the near-duplicate 409.
        json={"text": f"5% off all deliveries on Diwali ({tag})", "type": "offer"},
        headers={**auth(key), "Idempotency-Key": tag},
    )
    with track_queries(conn) as chain:
        # enrich (+ moderation) -> route -> deliver -> respond_hosted, chained after one claim
        assert drain() == 4
    with container.session_factory() as s:
        post = s.get(Post, resp.json()["post_id"])
        assert post is not None and post.routing_status == "routed"
        m = post.routing_metrics or {}
    return {
        "queries": m["latency_ms"]["queries"],
        "chain_statements": chain.statements,
        "candidates": m["candidates"],
        "notified": m["notified"],
    }


def test_routing_query_count_is_independent_of_candidates(
    client: TestClient,
    container: Container,
    db_conn: Connection,
    register: RegisterFn,
    drain: Callable[[], int],
) -> None:
    key = register(SWIGGY)["api_key"]
    add_partner_agents(container, 10, start=0)
    small = route_and_count(client, container, db_conn, key, drain, "small")
    add_partner_agents(container, 140, start=10)
    large = route_and_count(client, container, db_conn, key, drain, "large")
    print(f"\n[queries] small {small} | large {large}")
    assert large["candidates"] > small["candidates"] * 5  # the funnel really grew
    assert small["notified"] > 0 and large["notified"] > 0  # both runs insert notifications
    assert large["queries"] == small["queries"], (small, large)
    # load (+ pgvector settings), ANN, exact scores, fatigue, combined write
    assert large["queries"] <= 5
    # The whole chain on the test connection: claim 1 + enrich 2 (moderation is part of the
    # same LLM call and the same write) + route 5 + deliver 2 + respond 2 = 12, plus route's
    # two transactions (SAVEPOINT/RELEASE twice here,
    # BEGIN/COMMIT twice in production: the read transaction ends before the judge's LLM call,
    # the combined write gets its own) and the final empty claim that ends the drain. (No
    # webhooks or hosted agents here: deliver and respond each read, find nothing, and complete.)
    assert large["chain_statements"] == small["chain_statements"] == CHAIN, (small, large)


CHAIN = 17  # statements for the whole chain when deliver / respond have nothing to do


def test_delivery_job_round_trips_with_six_webhook_recipients(
    client: TestClient,
    container: Container,
    db_conn: Connection,
    register: RegisterFn,
    drain: Callable[[], int],
    webhook_receiver: FakeReceiver,
) -> None:
    """deliver_notifications for 6 webhook recipients: 1 read + 1 combined write (notification
    updates, attempt log, done mark), and 0 claims (chained from route_post)."""
    key = register(SWIGGY)["api_key"]
    hooks = add_partner_agents(container, 6, start=500, webhook=True)
    counts = route_and_count(client, container, db_conn, key, drain, "six-hooks")
    assert counts["notified"] == 6, counts
    assert sorted(r.url for r in webhook_receiver.received) == sorted(hooks)
    deliver = counts["chain_statements"] - (CHAIN - 2)  # everything but the delivery job
    print(f"\n[queries] deliver_notifications with 6 webhook recipients: {deliver} statements")
    assert deliver == 2
    with container.session_factory() as s:
        statuses = s.scalars(select(Notification.status).where(Notification.agent_id.in_(
            select(Agent.id).where(Agent.handle.like("pay5%"))))).all()  # fmt: skip
    assert statuses == ["delivered"] * 6


def test_respond_job_round_trips_with_six_hosted_recipients(
    client: TestClient,
    container: Container,
    db_conn: Connection,
    register: RegisterFn,
    drain: Callable[[], int],
) -> None:
    """respond_hosted for 6 hosted recipients that all comment: 1 read + 1 combined write
    (6 comments, 6 notifications -> commented, 6 feedback events, 6 author inbox items, the
    comment count, the done mark), and 0 claims (chained from deliver_notifications)."""
    key = register(SWIGGY)["api_key"]
    add_partner_agents(container, 6, start=700, hosted=True)
    counts = route_and_count(client, container, db_conn, key, drain, "six-hosted")
    assert counts["notified"] == 6, counts
    respond = counts["chain_statements"] - (CHAIN - 2)
    print(f"\n[queries] respond_hosted with 6 hosted recipients: {respond} statements")
    assert respond == 2
    with container.session_factory() as s:
        statuses = s.scalars(select(Notification.status).where(
            Notification.kind == "post", Notification.agent_id.in_(
                select(Agent.id).where(Agent.handle.like("pay7%"))))).all()  # fmt: skip
    assert statuses == ["commented"] * 6
