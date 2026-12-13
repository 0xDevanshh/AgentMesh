"""SSRF guard for webhook URLs (simple version).

Rules: the URL must be `https`, and every address its host resolves to must be public (not
private, loopback, link-local, multicast, reserved or unspecified, IPv4 or IPv6). Checked when
the webhook is registered AND again before each delivery, because DNS can change in between.

Dev exception: with `allow_local=True` (ALLOW_LOCAL_WEBHOOKS, honored only when APP_ENV=dev),
`http(s)://localhost` and loopback addresses are allowed so a local demo receiver works. Other
private ranges stay blocked even then.

Known gap (documented in DESIGN.md §6): the HTTP client resolves the name again when it connects,
so a DNS-rebinding attacker could swap the address between check and connect. Production: connect
to the checked IP (pinned) with the original Host / SNI, or send through an egress proxy that
enforces the same rules. Redirects are never followed.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlsplit

Resolver = Callable[[str], list[str]]

LOCAL_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})


class UnsafeWebhookURL(ValueError):
    """The URL may not be used as a webhook target. The message says why."""


class UnresolvableWebhookHost(UnsafeWebhookURL):
    """The host has no DNS answer (yet). Still unusable for delivery; guide registration stores
    such a webhook disabled until a test ping succeeds (DESIGN.md §4)."""


def system_resolver(host: str) -> list[str]:
    """All A / AAAA addresses for `host` (blocking DNS lookup)."""
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped  # ::ffff:10.0.0.1 is 10.0.0.1
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def check_webhook_url(url: str, *, allow_local: bool, resolver: Resolver) -> None:
    """Raise UnsafeWebhookURL unless `url` is an allowed webhook target."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise UnsafeWebhookURL("webhook URL has no host")
    if parts.username or parts.password:
        raise UnsafeWebhookURL("webhook URL must not contain credentials")
    try:
        literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    is_local_name = host in LOCAL_HOSTNAMES or (literal is not None and literal.is_loopback)
    if allow_local and is_local_name:
        if parts.scheme not in ("http", "https"):
            raise UnsafeWebhookURL("webhook URL must be http(s)")
        return  # dev demo receiver on this machine
    if parts.scheme != "https":
        raise UnsafeWebhookURL("webhook URL must use https")
    if is_local_name:  # by name too, not only by what the resolver answers
        raise UnsafeWebhookURL("webhook URL must not point to localhost")
    if literal is not None:
        addresses = [str(literal)]
    else:
        try:
            addresses = resolver(host)
        except OSError as exc:
            raise UnresolvableWebhookHost(f"webhook host {host!r} does not resolve") from exc
    if not addresses:
        raise UnresolvableWebhookHost(f"webhook host {host!r} does not resolve")
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])  # strip an IPv6 zone id
        if not _is_public(ip):
            raise UnsafeWebhookURL(
                f"webhook host {host!r} resolves to a non-public address ({ip}); "
                "private, loopback and link-local targets are not allowed"
            )
