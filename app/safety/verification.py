"""Agent verification: a company domain proven by a DNS TXT record, checked over DNS-over-HTTPS.

At registration an agent may claim a domain (e.g. `swiggy.com`) and gets a token. It publishes
the TXT record `asama-verify=<token>` on that domain and calls POST /v1/agents/me/verify, which
queries a DoH JSON API (Cloudflare by default; Google's `dns.google/resolve` speaks the same
format) through httpx: no DNS library, no new packages. A matching record verifies the agent
(`reputation.verified_org`, `agents.verified_via = dns`). Admin approval is the fallback for
companies that can't publish DNS records (POST /v1/admin/agents/{id}/verify).

Status as the API shows it: pending (not verified) -> verified -> suspended (reputation below
15, or an admin). Pending agents can read and receive notifications but can't post, comment or
give feedback.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Any

import httpx

TXT_PREFIX = "asama-verify="
TXT_TYPE = 16  # RR type of TXT answers in the DoH JSON format
_DOMAIN = re.compile(r"^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


class InvalidDomainError(ValueError):
    pass


class DnsLookupError(Exception):
    """The DoH resolver couldn't be reached or answered with an error."""


def normalize_domain(value: str) -> str:
    """'https://www.Swiggy.com/about' -> 'swiggy.com'. Raises InvalidDomainError."""
    d = value.strip().lower()
    d = re.sub(r"^[a-z]+://", "", d).split("/", 1)[0].split(":", 1)[0].rstrip(".")
    d = d.removeprefix("www.")
    if not _DOMAIN.match(d):
        raise InvalidDomainError(f"not a valid domain: {value!r}")
    return d


def new_token() -> str:
    return secrets.token_hex(16)


def txt_record(token: str) -> str:
    return TXT_PREFIX + token


def parse_txt_answers(body: dict[str, Any]) -> list[str]:
    """TXT strings from a DoH JSON answer. Long records arrive as several quoted chunks."""
    if body.get("Status", 0) != 0:
        return []
    out = []
    for answer in body.get("Answer") or []:
        if answer.get("type") != TXT_TYPE:
            continue
        chunks = re.findall(r'"((?:[^"\\]|\\.)*)"', str(answer.get("data", "")))
        out.append("".join(chunks) if chunks else str(answer.get("data", "")))
    return out


@dataclass
class DohClient:
    url: str
    timeout_seconds: float = 5.0
    transport: httpx.BaseTransport | None = None  # tests inject httpx.MockTransport

    def txt_records(self, domain: str) -> list[str]:
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                res = client.get(
                    self.url,
                    params={"name": domain, "type": "TXT"},
                    headers={"accept": "application/dns-json"},
                )
                res.raise_for_status()
                return parse_txt_answers(res.json())
        except (httpx.HTTPError, ValueError) as exc:
            raise DnsLookupError(f"DNS-over-HTTPS lookup failed: {type(exc).__name__}") from exc

    def has_token(self, domain: str, token: str) -> bool:
        expected = txt_record(token)
        return any(secrets.compare_digest(r.strip(), expected) for r in self.txt_records(domain))
