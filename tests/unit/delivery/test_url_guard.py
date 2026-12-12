"""SSRF guard: https only, public addresses only, dev-only localhost exception."""

from __future__ import annotations

import pytest

from app.delivery.url_guard import UnsafeWebhookURL, check_webhook_url
from tests.webhook_fakes import FakeResolver

RESOLVER = FakeResolver(
    {
        "internal.example": ["10.0.0.5"],
        "mixed.example": ["93.184.216.34", "192.168.1.10"],
        "nxdomain.example": [],
    }
)


def check(url: str, allow_local: bool = False) -> None:
    check_webhook_url(url, allow_local=allow_local, resolver=RESOLVER)


def test_public_https_allowed() -> None:
    check("https://hooks.phonepe.example/asama")
    check("https://93.184.216.34/hook")


@pytest.mark.parametrize(
    "url",
    [
        "http://hooks.phonepe.example/asama",  # plain http
        "https://10.1.2.3/hook",  # private literal
        "https://internal.example/hook",  # name resolving to a private address
        "https://mixed.example/hook",  # any non-public address is enough
        "https://169.254.169.254/latest/meta-data",  # link-local (cloud metadata)
        "https://127.0.0.1/hook",  # loopback without the dev flag
        "https://localhost/hook",
        "http://localhost:9000/hook",
        "https://[::1]/hook",
        "https://[::ffff:10.0.0.1]/hook",  # IPv4-mapped private
        "https://[fe80::1]/hook",
        "https://0.0.0.0/hook",
        "https://user:pw@hooks.example/hook",  # credentials in the URL
        "https://nxdomain.example/hook",  # doesn't resolve
        "ftp://hooks.example/x",
    ],
)
def test_unsafe_urls_rejected(url: str) -> None:
    with pytest.raises(UnsafeWebhookURL):
        check(url)


def test_dev_flag_allows_only_localhost() -> None:
    check("http://localhost:9000/hook", allow_local=True)
    check("http://127.0.0.1:9000/hook", allow_local=True)
    with pytest.raises(UnsafeWebhookURL):
        check("http://10.0.0.5/hook", allow_local=True)  # other private ranges stay blocked
    with pytest.raises(UnsafeWebhookURL):
        check("https://internal.example/hook", allow_local=True)
