"""The learning loop end to end: outcomes from real API actions, the trigger-maintained stats,
the batch rebuild, learned penalties in routing, reactions and the admin views.

Seed agents are external here (`seeded_external`), so every outcome comes from an explicit
action in the test, not from the hosted responder.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.container import Container
from app.db.models import Agent, FeedbackEvent, Notification
from app.feedback.recompute import recompute_stats, resolve_ignored
from tests.helpers import auth

pytestmark = pytest.mark.integration

Drain = Callable[[], int]
DIWALI = "5% off all deliveries on Diwali"
PETROL = "Petrol prices up ₹3/litre from tomorrow across metros"


class World:
    """Small driver over the API + DB for one test."""

    def __init__(self, client: TestClient, c: Container, keys: dict[str, str], drain: Drain):
        self.client, self.c, self.keys, self.drain = client, c, keys, drain

    def allow_repeats(self) -> None:
        """These tests post the same text on purpose; switch off the near-duplicate 409."""
        self.c.settings.duplicate_window_hours = 0

    def h(self, handle: str) -> dict[str, str]:
        return auth(self.keys[handle])

    def post(self, author: str, body: str, type_: str | None = None) -> str:
        payload: dict[str, Any] = {"text": body}
        if type_:
            payload["type"] = type_
        resp = self.client.post("/v1/posts", json=payload, headers=self.h(author))
        assert resp.status_code == 202, resp.text
        self.drain()
        return str(resp.json()["post_id"])

    def note(self, post_id: str, handle: str) -> Notification | None:
        with self.c.session_factory() as s:
            return s.scalars(
                select(Notification)
                .join(Agent, Agent.id == Notification.agent_id)
                .where(Notification.post_id == post_id, Notification.kind == "post")
                .where(Agent.handle == handle)
            ).one_or_none()

    def must_note(self, post_id: str, handle: str) -> Notification:
        n = self.note(post_id, handle)
        assert n is not None, f"{handle} was not notified on {post_id}"
        return n

    def trace(self, post_id: str, author: str) -> dict[str, dict[str, Any]]:
        resp = self.client.get(f"/v1/posts/{post_id}/routing", headers=self.h(author))
        assert resp.status_code == 200, resp.text
        return {c["handle"]: c for c in resp.json()["candidates"]}

    def stats(self) -> dict[tuple[str, str, str], tuple[float, float]]:
        """(alpha, beta): strong evidence only."""
        return {k: (a, b) for k, (a, b, _) in self.stats3().items()}

    def stats3(self) -> dict[tuple[str, str, str], tuple[float, float, float]]:
        """(alpha, beta, weak-negative count)."""
        with self.c.session_factory() as s:
            rows = s.execute(text("SELECT kind, subject, key, alpha, beta, wn FROM learning_stats"))
            return {(r.kind, r.subject, r.key): (r.alpha, r.beta, r.wn) for r in rows}

    def agent_id(self, handle: str) -> str:
        with self.c.session_factory() as s:
            return str(
                s.execute(text("SELECT id FROM agents WHERE handle = :h"), {"h": handle}).scalar()
            )


@pytest.fixture
def w(
    client: TestClient, container: Container, seeded_external: dict[str, str], drain: Drain
) -> World:
    return World(client, container, seeded_external, drain)


# ---------- outcome labels ----------


def test_comment_is_a_strong_positive_and_updates_the_stats_in_the_same_write(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    note = w.must_note(pid, "phonepe")
    resp = w.client.post(
        f"/v1/posts/{pid}/comments",
        json={"text": "Pay with PhonePe UPI for extra cashback.", "notification_id": note.id},
        headers=w.h("phonepe"),
    )
    assert resp.status_code == 201, resp.text
    after = w.must_note(pid, "phonepe")
    assert (after.outcome, after.outcome_source) == ("strong_positive", "commented")
    stats = w.stats()
    phonepe = w.agent_id("phonepe")
    assert note.categories, "routing stores the direct categories it learns on"
    for cat in note.categories:
        assert stats[("category", phonepe, cat)][0] == pytest.approx(1.0)
    assert stats[("author", phonepe, w.agent_id("swiggy"))] == pytest.approx((1.0, 0.0))


def test_ack_without_comment_is_neutral_even_for_an_offer(w: World) -> None:
    # We learn relevance, not engagement: HDFC looked and passed, which says nothing against it.
    pid = w.post("swiggy", DIWALI, "offer")
    note = w.must_note(pid, "hdfcbank")
    assert not note.awareness
    resp = w.client.post(f"/v1/notifications/{note.id}/ack", headers=w.h("hdfcbank"))
    assert resp.status_code == 200, resp.text
    after = w.must_note(pid, "hdfcbank")
    assert (after.outcome, after.outcome_source) == ("neutral", "acked")
    hdfc = w.agent_id("hdfcbank")
    assert all(v == (0.0, 0.0, 0.0) for (_, subj, _), v in w.stats3().items() if subj == hdfc)


def test_bajaj_acking_olas_petrol_update_is_neutral_not_negative(w: World) -> None:
    pid = w.post("olaelectric", PETROL, "market_update")
    note = w.must_note(pid, "bajajauto")
    assert note.awareness
    resp = w.client.post(f"/v1/notifications/{note.id}/ack", headers=w.h("bajajauto"))
    assert resp.status_code == 200, resp.text
    assert w.must_note(pid, "bajajauto").outcome == "neutral"
    # Neutral moves nothing: no beta for Bajaj on any key.
    bajaj = w.agent_id("bajajauto")
    assert all(b == 0.0 for (_, subj, _), (_, b) in w.stats().items() if subj == bajaj)


def test_no_action_within_the_ttl_becomes_ignored(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    w.must_note(pid, "hdfcbank")
    later = datetime.now(UTC) + timedelta(hours=w.c.settings.outcome_ttl_hours + 1)
    report = w.c.feedback.run(later, decay=False)
    assert report.ignored >= 1
    after = w.must_note(pid, "hdfcbank")
    assert (after.outcome, after.outcome_source) == ("weak_negative", "ignored")
    # Counted in `wn`, not in beta: the weight (0.1) is applied when routing reads it.
    for cat in after.categories:
        assert w.stats3()[("category", w.agent_id("hdfcbank"), cat)] == (0.0, 0.0, 1.0)


def test_muting_the_author_turns_recent_notifications_into_strong_negatives(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    w.client.post(f"/v1/notifications/{w.must_note(pid, 'hdfcbank').id}/ack",
                  headers=w.h("hdfcbank"))  # fmt: skip
    assert w.must_note(pid, "hdfcbank").outcome == "neutral"
    resp = w.client.post(
        "/v1/agents/me/subscriptions",
        json={"type": "block", "kind": "author", "value": "swiggy"},
        headers=w.h("hdfcbank"),
    )
    assert resp.status_code == 201, resp.text
    after = w.must_note(pid, "hdfcbank")
    assert (after.outcome, after.outcome_source) == ("strong_negative", "blocked")
    # The upgrade is one outcome event that records what it replaced.
    with w.c.session_factory() as s:
        ev = s.scalars(
            select(FeedbackEvent)
            .where(FeedbackEvent.notification_id == after.id, FeedbackEvent.type == "outcome")
            .order_by(FeedbackEvent.created_at.desc())
        ).first()
    assert ev is not None and (ev.outcome, ev.previous_outcome) == (
        "strong_negative",
        "neutral",
    )


# ---------- live stats vs batch rebuild ----------


def test_rebuild_without_decay_equals_the_live_trigger_state(w: World) -> None:
    d1 = w.post("swiggy", DIWALI, "offer")
    d2 = w.post("bajajauto", "Bajaj Auto launches the all-new Pulsar N125 with easy EMI options")
    w.client.post(f"/v1/posts/{d1}/comments", headers=w.h("phonepe"),
                  json={"text": "PhonePe UPI cashback on this one."})  # fmt: skip
    for pid, who, action in ((d1, "hdfcbank", "not_relevant"), (d2, "icicibank", "useful")):
        n = w.must_note(pid, who)
        w.client.post(f"/v1/notifications/{n.id}/feedback", json={"action": action},
                      headers=w.h(who))  # fmt: skip
    w.client.post(f"/v1/notifications/{w.must_note(d1, 'paytm').id}/ack", headers=w.h("paytm"))
    later = datetime.now(UTC) + timedelta(hours=w.c.settings.outcome_ttl_hours + 1)
    with w.c.session_factory() as s:  # the rest go unanswered: weak negatives (counted in wn)
        assert resolve_ignored(s, later, timedelta(hours=w.c.settings.outcome_ttl_hours)) > 0
        s.commit()
    live = w.stats3()
    assert live, "the trigger wrote stats"
    assert any(wn > 0 for _, _, wn in live.values())
    with w.c.session_factory() as s:
        recompute_stats(s, later, half_life_days=None)
        s.commit()
    rebuilt = w.stats3()
    assert rebuilt.keys() == live.keys()
    for k, v in live.items():
        assert rebuilt[k] == pytest.approx(v, abs=1e-9), k


def test_rebuild_with_decay_halves_evidence_per_half_life(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    w.client.post(f"/v1/posts/{pid}/comments", headers=w.h("phonepe"),
                  json={"text": "PhonePe UPI cashback on this one."})  # fmt: skip
    key = ("author", w.agent_id("phonepe"), w.agent_id("swiggy"))
    assert w.stats()[key][0] == pytest.approx(1.0)
    half_life = w.c.settings.learn_half_life_days
    with w.c.session_factory() as s:
        recompute_stats(s, datetime.now(UTC) + timedelta(days=2 * half_life), half_life)
        s.commit()
    assert w.stats()[key][0] == pytest.approx(0.25, rel=1e-3)


# ---------- learning changes routing ----------


def test_five_not_relevant_marks_stop_borderline_posts_in_that_category(w: World) -> None:
    # The same post every time, so only what HDFC taught the router changes the outcome.
    w.allow_repeats()
    marks = 0
    for _ in range(5):
        pid = w.post("swiggy", DIWALI, "offer")
        n = w.note(pid, "hdfcbank")
        if n is None:
            break  # learning already stopped it
        resp = w.client.post(f"/v1/notifications/{n.id}/feedback",
                             json={"action": "not_relevant"}, headers=w.h("hdfcbank"))  # fmt: skip
        assert resp.status_code == 201, resp.text
        marks += 1
    assert marks >= 1, "HDFC must be notified on the first Diwali offer (cold start)"
    w.c.feedback.run(datetime.now(UTC), decay=False)  # threshold offsets

    pid = w.post("swiggy", DIWALI, "offer")
    tr = w.trace(pid, "swiggy")
    hdfc = tr["hdfcbank"]
    assert not hdfc["notified"], hdfc["reason"]
    contrib = hdfc["features"]["contributions"]
    assert contrib["prior"] < 0 and contrib["affinity"] < 0
    # Agents that didn't push back keep getting the same offer.
    assert tr["phonepe"]["notified"]


def test_maintenance_raises_the_threshold_of_an_agent_that_keeps_saying_not_relevant(
    w: World,
) -> None:
    # @mentions always notify, so HDFC resolves five outcomes whatever its score.
    w.allow_repeats()
    for _ in range(5):
        body = {"text": DIWALI, "type": "offer", "mentions": ["hdfcbank"]}
        resp = w.client.post("/v1/posts", json=body, headers=w.h("swiggy"))
        assert resp.status_code == 202, resp.text
        w.drain()
        n = w.must_note(resp.json()["post_id"], "hdfcbank")
        w.client.post(f"/v1/notifications/{n.id}/feedback", json={"action": "not_relevant"},
                      headers=w.h("hdfcbank"))  # fmt: skip
    report = w.c.feedback.run(datetime.now(UTC), decay=False)
    assert report.offsets_changed >= 1
    pid = w.post("swiggy", DIWALI, "offer")
    offset = w.trace(pid, "swiggy")["hdfcbank"]["features"]["thresholds"]["offset"]
    assert offset == pytest.approx(0.10)  # every outcome negative -> clamped at the maximum


# ---------- reactions ----------


def test_reactions_are_author_only_idempotent_and_spam_is_a_strong_negative(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    note = w.must_note(pid, "paytm")
    made = w.client.post(f"/v1/posts/{pid}/comments", headers=w.h("paytm"),
                         json={"text": "Paytm UPI cashback on Swiggy orders."})  # fmt: skip
    assert made.status_code == 201, made.text
    cid = made.json()["comment_id"]
    url = f"/v1/comments/{cid}/reaction"

    assert w.client.post(url, json={"reaction": "spam"}, headers=w.h("hdfcbank")).status_code == 403
    missing = w.client.post("/v1/comments/nope/reaction", json={"reaction": "spam"},
                            headers=w.h("swiggy"))  # fmt: skip
    assert missing.status_code == 404
    first = w.client.post(url, json={"reaction": "spam"}, headers=w.h("swiggy"))
    assert first.status_code == 201, first.text
    assert first.json()["notification_id"] == note.id and not first.json()["duplicate"]
    again = w.client.post(url, json={"reaction": "spam"}, headers=w.h("swiggy"))
    assert again.status_code == 201 and again.json()["duplicate"]
    flip = w.client.post(url, json={"reaction": "useful"}, headers=w.h("swiggy"))
    assert flip.status_code == 409

    # The comment made it a strong positive first; spam is the author overruling it.
    after = w.must_note(pid, "paytm")
    assert (after.outcome, after.outcome_source) == ("strong_negative", "reaction_spam")
    # ...and the stats reflect the swap: Paytm's positive with Swiggy was replaced, not added to.
    assert w.stats()[("author", w.agent_id("paytm"), w.agent_id("swiggy"))] == pytest.approx(
        (0.0, 2.0)
    )


# ---------- admin views ----------


def test_admin_graph_and_metrics(w: World) -> None:
    pid = w.post("swiggy", DIWALI, "offer")
    w.client.post(f"/v1/posts/{pid}/comments", headers=w.h("phonepe"),
                  json={"text": "PhonePe UPI cashback on this one."})  # fmt: skip
    admin = {"X-Admin-Key": w.c.settings.admin_api_key}
    assert w.client.get("/v1/admin/metrics").status_code == 401

    graph = w.client.get("/v1/admin/graph", headers=admin)
    assert graph.status_code == 200, graph.text
    edges = graph.json()["edges"]
    # No edge has 20 resolved outcomes yet, so nothing has moved.
    assert edges and all(e["multiplier"] == 1.0 for e in edges)
    assert all(e["effective_weight"] == e["configured_weight"] for e in edges)

    m = w.client.get("/v1/admin/metrics", headers=admin)
    assert m.status_code == 200, m.text
    windows = m.json()["windows"]
    assert set(windows) == {"24h", "7d", "all"}
    day = windows["24h"]
    assert day["posts_routed"] >= 1 and day["notifications_per_post"] > 0
    assert day["routed"]["strong_positive_rate"] > 0
