"""Fetching a web page somebody else chose, without becoming their proxy.

A "website" knowledge source is a URL typed by a user. Fetching it from inside
our network is a server-side request forgery risk: the URL could point at a
cloud metadata endpoint, an internal admin page or a database port. So:

* only http and https;
* the host must resolve to public addresses only, every one of them;
* the connection goes to the address that was checked, not to a second DNS
  answer (which is how a DNS-rebinding attack gets around a check);
* redirects are followed by hand, a few at most, each one checked again;
* the response is size-capped and must be text.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from yatendi.application.ports.content import Fetched

_ALLOWED_TYPES = ("text/html", "text/plain", "text/markdown", "application/xhtml+xml")


class UnsafeUrl(ValueError):
    pass


async def resolve_public(url: str) -> tuple[str, str]:
    """Check the URL and return (host, one public IP address to connect to)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeUrl("only http and https URLs can be fetched")
    if parts.username or parts.password:
        raise UnsafeUrl("URLs with credentials are not fetched")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        resolved = await asyncio.get_running_loop().getaddrinfo(
            parts.hostname, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise UnsafeUrl(f"cannot resolve {parts.hostname}") from exc
    addresses = [str(info[4][0]) for info in resolved]
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise UnsafeUrl(f"{parts.hostname} resolves to a non-public address")
    if not addresses:
        raise UnsafeUrl(f"cannot resolve {parts.hostname}")
    return parts.hostname, addresses[0]


class SafePageFetcher:
    def __init__(
        self, *, timeout_seconds: float = 10.0, max_bytes: int = 2_000_000, max_redirects: int = 3
    ) -> None:
        self._timeout = timeout_seconds
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects

    async def fetch(self, url: str) -> Fetched:
        # trust_env=False: proxy settings from the environment must not reroute this.
        async with httpx.AsyncClient(timeout=self._timeout, trust_env=False) as client:
            for _ in range(self._max_redirects + 1):
                host, address = await resolve_public(url)
                parts = urlsplit(url)
                literal = f"[{address}]" if ":" in address else address
                netloc = f"{literal}:{parts.port}" if parts.port else literal
                pinned = urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))
                request = client.build_request(
                    "GET",
                    pinned,
                    headers={"Host": parts.netloc, "User-Agent": "knowledge-ingest/0.1"},
                    # TLS still presents and verifies the real host name.
                    extensions={"sni_hostname": host},
                )
                response = await client.send(request, stream=True)
                try:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("location", ""))
                        continue
                    response.raise_for_status()
                    media_type = response.headers.get("content-type", "").split(";")[0].strip()
                    if media_type.lower() not in _ALLOWED_TYPES:
                        raise ValueError(f"not a text page: {media_type or 'no content type'}")
                    body = bytearray()
                    async for piece in response.aiter_bytes():
                        body.extend(piece)
                        if len(body) > self._max_bytes:
                            raise ValueError("the page is too large")
                    return Fetched(media_type.lower(), bytes(body))
                finally:
                    await response.aclose()
        raise ValueError("too many redirects")
