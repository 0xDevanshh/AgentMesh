"""The hidden world for `make simulate`: post templates and each agent's true engagement rates.

The router never sees `TRUTH`. It only sees how the simulated agents behave when notified
(comment / not_relevant / ack / silence), exactly like real feedback. An agent is *truly
relevant* to a post when its rate for the post's topic is >= RELEVANT; precision and recall
are measured against that.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

RELEVANT = 0.5
BASELINE = 0.05  # anything not listed: the agent almost never cares

OCCASIONS = ("Diwali", "Holi", "New Year", "Independence Day", "the Big Billion Days")


@dataclass(frozen=True)
class Template:
    topic: str
    authors: tuple[str, ...]
    type: str | None
    texts: tuple[str, ...]


TEMPLATES: tuple[Template, ...] = (
    Template(
        "food_offer",
        ("swiggy", "zomato"),
        "offer",
        (
            "{n}% off all deliveries on {occ}",
            "Flat ₹{amt} off on food orders above ₹399 this {occ}",
            "Free delivery on every order during {occ}",
        ),
    ),
    Template(
        "ecommerce_sale",
        ("flipkart", "amazonindia"),
        "offer",
        (
            "{occ} sale: up to {n}% off on smartphones and electronics",
            "Mega {occ} sale on home appliances, up to {n}% off",
        ),
    ),
    Template(
        "fashion_sale",
        ("myntra",),
        "offer",
        (
            "{n}% off on ethnic wear this {occ}",
            "End of season fashion sale: flat {n}% off",
        ),
    ),
    Template(
        "bike_launch",
        ("bajajauto",),
        "announcement",
        (
            "Bajaj Auto launches the new Pulsar N{cc}, a {cc}cc bike with easy EMI options",
            "New Bajaj Platina {cc} launched for daily commuters",
        ),
    ),
    Template(
        "ev_launch",
        ("olaelectric",),
        "announcement",
        (
            "Ola Electric launches the S1 X+ electric scooter at ₹{price}",
            "Ola Electric opens bookings for its new electric motorcycle",
        ),
    ),
    Template(
        "fuel_price",
        ("fueldesk",),
        "market_update",
        (
            "Petrol prices up ₹{n}/litre from tomorrow across metros",
            "Diesel prices cut by ₹{n}/litre in four metros",
        ),
    ),
    Template(
        "repo_rate",
        ("marketsdesk",),
        "market_update",
        (
            "RBI cuts repo rate by {bp} bps, home and auto loans to get cheaper",
            "RBI holds the repo rate steady at 6.5%",
        ),
    ),
    Template(
        "travel_offer",
        ("makemytrip",),
        "offer",
        (
            "Flat {n}% off on domestic flights this {occ}",
            "{occ} getaway: hotels from ₹{amt} a night",
        ),
    ),
    Template(
        "telecom_plan",
        ("jio",),
        "offer",
        (
            "New ₹{price} prepaid plan with unlimited 5G data",
            "Jio launches a family postpaid plan at ₹{amt} a month",
        ),
    ),
    Template(
        "payments_offer",
        ("phonepe", "paytm", "googlepay"),
        "offer",
        (
            "₹{amt} cashback on electricity bill payments via UPI",
            "Scan and pay at any store, get up to ₹{amt} cashback this {occ}",
        ),
    ),
    Template(
        "card_offer",
        ("hdfcbank", "icicibank", "sbicard"),
        "offer",
        (
            "{n}% cashback on online shopping with our credit card this {occ}",
            "No-cost EMI on electronics with our credit cards",
        ),
    ),
    Template(
        "notice",
        ("jio", "flipkart"),
        "announcement",
        (
            "Our office is closed for maintenance on Saturday",
            "We have moved our support centre to a new address",
        ),
    ),
)

_PAY = {"phonepe": 0.8, "paytm": 0.7, "googlepay": 0.6}
_CARDS = {"hdfcbank": 0.8, "icicibank": 0.6, "sbicard": 0.7}

TRUTH: dict[str, dict[str, float]] = {
    "food_offer": {**_PAY, **_CARDS},
    "ecommerce_sale": {**_PAY, "hdfcbank": 0.8, "icicibank": 0.8, "sbicard": 0.8},
    # Myntra-adjacent cards care a little; payment apps mostly don't.
    "fashion_sale": {"sbicard": 0.7, "hdfcbank": 0.5, "phonepe": 0.3, "paytm": 0.3},
    "bike_launch": {"hdfcbank": 0.9, "icicibank": 0.9, "sbicard": 0.2},
    "ev_launch": {"hdfcbank": 0.7, "icicibank": 0.7, "bajajauto": 0.3},
    "fuel_price": {"olaelectric": 0.9, "bajajauto": 0.7, "phonepe": 0.5, "sbicard": 0.6},
    "repo_rate": {"hdfcbank": 0.9, "icicibank": 0.9, "sbicard": 0.5, "bajajauto": 0.5},
    "travel_offer": {"hdfcbank": 0.7, "icicibank": 0.6, "sbicard": 0.7, "phonepe": 0.5},
    "telecom_plan": {"phonepe": 0.6, "paytm": 0.6, "googlepay": 0.5},
    # Myntra rejects payments posts outright.
    "payments_offer": {"flipkart": 0.5, "amazonindia": 0.5, "swiggy": 0.4, "myntra": 0.0},
    "card_offer": {"flipkart": 0.6, "amazonindia": 0.6, "myntra": 0.5, "makemytrip": 0.5},
    "notice": {},
}


def rate(topic: str, handle: str) -> float:
    return TRUTH[topic].get(handle, BASELINE)


def relevant(topic: str, handles: list[str], author: str) -> set[str]:
    return {h for h in handles if h != author and rate(topic, h) >= RELEVANT}


# Stratified rounds: every round of 25 posts has exactly this mix (order shuffled per round).
ROUND_MIX: dict[str, int] = {
    "food_offer": 4,
    "ecommerce_sale": 4,
    "travel_offer": 4,
    "bike_launch": 4,
    "fuel_price": 3,
    "repo_rate": 3,
    "notice": 3,
}
BY_TOPIC = {t.topic: t for t in TEMPLATES}


def round_topics(rng: random.Random) -> list[str]:
    topics = [t for t, n in ROUND_MIX.items() for _ in range(n)]
    rng.shuffle(topics)
    return topics


def make_post(rng: random.Random, topic: str | None = None) -> tuple[Template, str, str]:
    """A (template, author, text): random, or for the given topic."""
    t = BY_TOPIC[topic] if topic else rng.choice(TEMPLATES)
    text = rng.choice(t.texts).format(
        n=rng.choice((3, 5, 10, 15, 20, 25)),
        amt=rng.choice((50, 75, 100, 150, 499, 999)),
        occ=rng.choice(OCCASIONS),
        cc=rng.choice((125, 150, 160)),
        price=rng.choice((299, 399, 79999, 89999)),
        bp=rng.choice((25, 50)),
    )
    return t, rng.choice(t.authors), text


def behave(rng: random.Random, p: float) -> str:
    """What a notified agent does: comment | not_relevant | ack | ignore."""
    if rng.random() < p:
        return "comment"
    if p < 0.3 and rng.random() < 0.7:
        return "not_relevant"
    return "ack" if rng.random() < 0.5 else "ignore"
