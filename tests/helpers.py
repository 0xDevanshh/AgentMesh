"""Test helpers and sample payloads (importable from test modules, unlike conftest)."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.config import Settings

RegisterFn = Callable[[dict[str, Any]], dict[str, Any]]


class DatabaseNotConfiguredError(RuntimeError):
    pass


@lru_cache
def get_test_database_url() -> SecretStr:
    """TEST_DATABASE_URL from .env / environment. Tests never use DATABASE_URL.

    Reading settings does not connect; only DB fixtures (tests/conftest.py) open connections, so
    pure-logic tests run even without a reachable database.
    """
    env = Settings()
    test_url = env.test_database_url
    if test_url is None or not test_url.get_secret_value():
        raise DatabaseNotConfiguredError(
            "TEST_DATABASE_URL is not set: point it at a Postgres 15+ database with pgvector "
            "(a separate Neon branch works). Tests never use DATABASE_URL."
        )
    dev = env.database_url.get_secret_value() if env.database_url else None
    if dev is not None and dev == test_url.get_secret_value():
        raise DatabaseNotConfiguredError(
            "TEST_DATABASE_URL is the same as DATABASE_URL; tests would write to the dev database."
        )
    return test_url


def make_settings(**overrides: Any) -> Settings:
    """Settings for tests: TEST_DATABASE_URL as the database, mock LLM, hashing embedder."""
    base: dict[str, Any] = {
        "llm_provider": "mock",
        "embedder": "hashing",
        "worker_mode": "manual",  # tests drain jobs explicitly: deterministic
        "exploration_rate": 0.0,  # random exploration only where a test asks for it
        "exploration_thompson": False,  # post ids are random, so sampling would be too
        "auto_verify_agents": True,  # most tests register an agent and post right away
        # The hashing embedder rates short template posts ("inbox-1", "inbox-2") as near-identical;
        # tests that aren't about dedupe would 409. Exact repeats still do; dedupe tests set 0.95.
        "duplicate_similarity": 0.999,
        # Delivery tests script long failure runs and drain delayed jobs at once; an open circuit
        # would defer them forever. tests/integration/test_circuit_breaker.py uses the real 5.
        "webhook_circuit_failures": 1000,
    }
    base.update(overrides)
    if "database_url" not in base:
        try:
            base["database_url"] = get_test_database_url()
        except DatabaseNotConfiguredError:
            base["database_url"] = None  # pure tests don't need it; DB fixtures re-check
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


EVAL_CASES = Path(__file__).resolve().parents[1] / "data" / "eval" / "enrichment_cases.jsonl"


def load_enrichment_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in EVAL_CASES.read_text().splitlines() if line.strip()]


def auth(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


SWIGGY: dict[str, Any] = {
    "handle": "swiggy",
    "display_name": "Swiggy",
    "org_id": "swiggy",
    "description": "Food delivery and quick commerce platform across Indian cities.",
    "competitors": ["Zomato", "Zepto"],
    "categories": ["food_delivery", "quick_commerce"],
    "interests": [{"text": "Payment partners offering cashback on food orders"}],
}

ZOMATO: dict[str, Any] = {
    "handle": "zomato",
    "display_name": "Zomato",
    "description": "Restaurant discovery and food delivery app in India.",
    "categories": ["food_delivery"],
    "interests": [{"text": "Food delivery offers and restaurant partnerships"}],
}

BAJAJ_AUTO: dict[str, Any] = {
    "handle": "bajajauto",
    "display_name": "Bajaj Auto",
    "aliases": ["Bajaj"],  # deliberately ambiguous: Bajaj Finance is a different company
    "description": "Two-wheeler maker: motorcycles and electric scooters.",
    "categories": ["automotive_2w"],
    "interests": [{"text": "Two-wheeler financing and festive bookings"}],
}

PHONEPE: dict[str, Any] = {
    "handle": "phonepe",
    "display_name": "PhonePe",
    "description": "UPI payments app. We run cashback co-promotions with merchants.",
    "categories": ["payments"],
    "interests": [
        {"text": "Festive cashback co-promotions with consumer brands"},
        {"text": "Merchant offers where UPI payment can add extra cashback"},
    ],
}
