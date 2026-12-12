from __future__ import annotations

from app.safety.auth import (
    constant_time_equals,
    generate_api_key,
    generate_webhook_secret,
    hash_api_key,
)


def test_api_keys_are_random_and_hashed() -> None:
    k1, k2 = generate_api_key(), generate_api_key()
    assert k1 != k2 and k1.startswith("asn_")
    assert hash_api_key(k1) == hash_api_key(k1)
    assert hash_api_key(k1) != hash_api_key(k2)
    assert len(hash_api_key(k1)) == 64 and k1 not in hash_api_key(k1)


def test_webhook_secret_and_compare() -> None:
    s = generate_webhook_secret()
    assert s.startswith("whsec_") and len(s) > 40
    assert constant_time_equals(s, s) and not constant_time_equals(s, s + "x")
