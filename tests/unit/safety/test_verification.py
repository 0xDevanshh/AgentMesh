"""Domain verification: normalization, TXT parsing, and the DNS-over-HTTPS client."""

from __future__ import annotations

import httpx
import pytest

from app.safety.verification import (
    DnsLookupError,
    DohClient,
    InvalidDomainError,
    new_token,
    normalize_domain,
    parse_txt_answers,
    txt_record,
)


@pytest.mark.parametrize(
    ("raw", "domain"),
    [
        ("Swiggy.in", "swiggy.in"),
        ("https://www.swiggy.in/diwali", "swiggy.in"),
        ("  phonepe.com.  ", "phonepe.com"),
    ],
)
def test_normalize_domain(raw: str, domain: str) -> None:
    assert normalize_domain(raw) == domain


@pytest.mark.parametrize("raw", ["localhost", "not a domain", "192.168.1.1", "x", "a..b.com"])
def test_invalid_domains_are_rejected(raw: str) -> None:
    with pytest.raises(InvalidDomainError):
        normalize_domain(raw)


def test_tokens_are_unique_and_the_record_is_prefixed() -> None:
    a, b = new_token(), new_token()
    assert a != b and len(a) >= 20
    assert txt_record(a) == f"asama-verify={a}"


def test_parse_txt_answers_joins_chunks_and_skips_other_types() -> None:
    body = {
        "Status": 0,
        "Answer": [
            {"type": 16, "data": '"asama-verify=abc" "def"'},
            {"type": 16, "data": '"v=spf1 -all"'},
            {"type": 5, "data": "alias.example.com."},
        ],
    }
    assert parse_txt_answers(body) == ["asama-verify=abcdef", "v=spf1 -all"]
    assert parse_txt_answers({"Status": 3}) == []  # NXDOMAIN


def doh(handler: httpx.MockTransport) -> DohClient:
    return DohClient("https://dns.test/dns-query", 2.0, transport=handler)


def test_doh_client_finds_the_token() -> None:
    seen: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"Status": 0, "Answer": [
            {"type": 16, "data": '"asama-verify=tok123"'}]})  # fmt: skip

    client = doh(httpx.MockTransport(handle))
    assert client.has_token("swiggy.in", "tok123")
    assert not client.has_token("swiggy.in", "other")
    assert seen[0].url.params["name"] == "swiggy.in" and seen[0].url.params["type"] == "TXT"
    assert seen[0].headers["accept"] == "application/dns-json"


def test_doh_failures_raise_a_lookup_error() -> None:
    client = doh(httpx.MockTransport(lambda r: httpx.Response(502)))
    with pytest.raises(DnsLookupError):
        client.txt_records("swiggy.in")
