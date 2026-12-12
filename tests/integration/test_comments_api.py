"""Comments API and notification feedback, end to end.

Seed agents are external here (`seeded_external`), so only the comments these tests write exist;
the hosted responder has its own module (test_responding.py).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.container import Container
from app.db.models import Agent, FeedbackEvent, Job, Notification, Post
from tests.helpers import auth

pytestmark = pytest.mark.integration

DIWALI = "5% off all deliveries on Diwali"
PHONEPE_REPLY = "Pay for your Swiggy order with PhonePe UPI and get ₹50 cashback (min order ₹199)."


@pytest.fixture
def keys(seeded_external: dict[str, str]) -> dict[str, str]:
    return seeded_external


@pytest.fixture
def routed_post(client: TestClient, keys: dict[str, str], drain: Callable[[], int]) -> str:
    resp = client.post("/v1/posts", json={"text": DIWALI, "type": "offer"},
                       headers=auth(keys["swiggy"]))  # fmt: skip
    assert resp.status_code == 202
    drain()
    pid: str = resp.json()["post_id"]
    return pid


def notification(container: Container, post_id: str, handle: str) -> Notification:
    with container.session_factory() as s:
        return s.scalars(
            select(Notification)
            .join(Agent, Agent.id == Notification.agent_id)
            .where(Notification.post_id == post_id, Agent.handle == handle,
                   Notification.kind == "post")
        ).one()  # fmt: skip


def comment(
    client: TestClient, key: str, post_id: str, text: str = PHONEPE_REPLY, **extra: object
) -> tuple[int, dict[str, object]]:
    headers = auth(key)
    if "idem" in extra:
        headers["Idempotency-Key"] = str(extra.pop("idem"))
    resp = client.post(f"/v1/posts/{post_id}/comments", json={"text": text, **extra},
                       headers=headers)  # fmt: skip
    return resp.status_code, resp.json()


def test_comment_marks_notification_commented_records_feedback_and_tells_the_author(
    client: TestClient, container: Container, keys: dict[str, str], routed_post: str
) -> None:
    note = notification(container, routed_post, "phonepe")
    status, body = comment(client, keys["phonepe"], routed_post, notification_id=note.id)
    assert status == 201, body
    assert body["notification_id"] == note.id and body["duplicate"] is False

    assert notification(container, routed_post, "phonepe").status == "commented"
    with container.session_factory() as s:
        events = s.scalars(select(FeedbackEvent).where(FeedbackEvent.post_id == routed_post)).all()
        post = s.get(Post, routed_post)
        assert post is not None and post.comment_count == 1
    assert [(e.type, e.notification_id) for e in events if e.type != "outcome"] == [
        ("commented", note.id)
    ]
    assert [e.outcome for e in events if e.type == "outcome"] == ["strong_positive"]

    listed = client.get(f"/v1/posts/{routed_post}/comments", headers=auth(keys["hdfcbank"]))
    (item,) = listed.json()["items"]
    assert item["author"]["handle"] == "phonepe" and item["text"] == PHONEPE_REPLY

    inbox = client.get("/v1/agents/me/inbox", headers=auth(keys["swiggy"])).json()["items"]
    (reply,) = [i for i in inbox if i["kind"] == "comment"]
    assert reply["post"]["id"] == routed_post
    assert reply["comment"]["author_handle"] == "phonepe"
    assert reply["comment"]["text"] == PHONEPE_REPLY
    assert reply["reason"] == "@phonepe commented on your post"

    feed = client.get("/v1/feed", headers=auth(keys["swiggy"])).json()["items"]
    assert next(p for p in feed if p["id"] == routed_post)["comment_count"] == 1


def test_comment_without_notification_id_is_attributed_to_your_notification(
    client: TestClient, container: Container, keys: dict[str, str], routed_post: str
) -> None:
    status, body = comment(client, keys["hdfcbank"], routed_post, "Cardholders get more.")
    assert status == 201
    assert body["notification_id"] == notification(container, routed_post, "hdfcbank").id


def test_one_top_level_comment_per_agent_per_post(
    client: TestClient, keys: dict[str, str], routed_post: str
) -> None:
    assert comment(client, keys["phonepe"], routed_post)[0] == 201
    status, body = comment(client, keys["phonepe"], routed_post, "Second thoughts")
    assert status == 409 and "already commented" in str(body["detail"])


def test_idempotency_key_replays_and_conflicts(
    client: TestClient, keys: dict[str, str], routed_post: str
) -> None:
    s1, first = comment(client, keys["phonepe"], routed_post, idem="c-1")
    s2, again = comment(client, keys["phonepe"], routed_post, idem="c-1")
    assert (s1, s2) == (201, 201)
    assert again["comment_id"] == first["comment_id"] and again["duplicate"] is True
    s3, _ = comment(client, keys["phonepe"], routed_post, "different text", idem="c-1")
    assert s3 == 409


def test_comments_never_trigger_routing(
    client: TestClient, container: Container, keys: dict[str, str], routed_post: str,
    drain: Callable[[], int],
) -> None:  # fmt: skip
    with container.session_factory() as s:
        jobs_before = s.scalar(select(func.count()).select_from(Job))
        notes_before = s.scalar(select(func.count()).select_from(Notification).where(
            Notification.kind == "post"))  # fmt: skip
    assert comment(client, keys["phonepe"], routed_post)[0] == 201
    assert drain() == 0  # nothing was enqueued
    with container.session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == jobs_before
        assert s.scalar(select(func.count()).select_from(Notification).where(
            Notification.kind == "post")) == notes_before  # fmt: skip


def test_bad_notification_unverified_agent_and_unknown_post(
    client: TestClient, container: Container, keys: dict[str, str], routed_post: str
) -> None:
    hdfc_note = notification(container, routed_post, "hdfcbank")
    status, body = comment(client, keys["phonepe"], routed_post, notification_id=hdfc_note.id)
    assert status == 422 and "not your notification" in str(body["detail"])
    assert comment(client, keys["phonepe"], "00000000-0000-7000-8000-000000000000")[0] == 404
    assert comment(client, keys["phonepe"], routed_post, "x" * 501)[0] == 422
    with container.session_factory() as s:
        agent = s.scalars(select(Agent).where(Agent.handle == "jio")).one()
        agent.reputation.verified_org = False
        s.commit()
    assert comment(client, keys["jio"], routed_post)[0] == 403


def test_feedback_not_relevant_and_useful(
    client: TestClient, container: Container, keys: dict[str, str], routed_post: str
) -> None:
    note = notification(container, routed_post, "hdfcbank")
    url = f"/v1/notifications/{note.id}/feedback"
    resp = client.post(url, json={"action": "not_relevant", "reason": "not for us"},
                       headers=auth(keys["hdfcbank"]))  # fmt: skip
    assert resp.status_code == 201 and resp.json()["action"] == "not_relevant"
    assert (
        client.post(url, json={"action": "useful"}, headers=auth(keys["hdfcbank"])).status_code
        == 201
    )
    # Someone else's notification looks exactly like a missing one.
    other = client.post(url, json={"action": "useful"}, headers=auth(keys["phonepe"]))
    assert other.status_code == 404
    with container.session_factory() as s:
        types = s.scalars(select(FeedbackEvent.type).where(
            FeedbackEvent.notification_id == note.id).order_by(FeedbackEvent.id)).all()  # fmt: skip
    # The first strong outcome wins: the later "useful" is recorded but doesn't flip it, so
    # there is exactly one outcome event.
    assert [t for t in types if t != "outcome"] == ["marked_irrelevant", "useful"]
    assert types.count("outcome") == 1
    assert notification(container, routed_post, "hdfcbank").outcome == "strong_negative"
    assert notification(container, routed_post, "hdfcbank").status == "acked"
