"""Keep live crawls off private, loopback, link-local and other non-public networks.

Two layers, one rule (`resolve_public`):

1. `unsafe_destination` is a pre-check the fetcher runs before each hop, so a refused URL
   gets a precise manifest reason (``unsafe_address``) without any request being sent.
2. `GuardedBackend` is the HTTP client's network backend. It resolves the host itself,
   refuses the connection if any address is not public, and connects the socket to one of
   the addresses it just validated. The client never resolves the name a second time, so
   DNS changes between check and connect (rebinding) cannot redirect the connection.

TLS is unchanged: certificate and hostname verification use the URL's host name (SNI), not
the IP the socket was pinned to. Only synthetic tests may allow private networks.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterable
from typing import Any

import httpcore
import httpx

Resolver = Callable[[str, int], list[str]]


class DestinationError(Exception):
    """Name resolution failed (a network failure, not a policy decision)."""


class UnsafeDestinationError(Exception):
    """The destination resolves to a non-public address; no connection was made."""


def system_resolver(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise DestinationError(f"cannot resolve {host}: {exc}") from exc
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def resolve_public(
    host: str, port: int, *, allow_private: bool, resolver: Resolver = system_resolver
) -> list[str]:
    """Resolve once; return the addresses, or raise if any of them is not public."""
    addresses = resolver(host, port)
    if not addresses:
        raise DestinationError(f"no addresses for {host}")
    if not allow_private and not all(_is_public(a) for a in addresses):
        raise UnsafeDestinationError(f"{host} resolves to a non-public address")
    return addresses


def unsafe_destination(
    host: str, port: int, *, allow_private: bool, resolver: Resolver = system_resolver
) -> str | None:
    """Pre-check: 'unsafe_address' if the host resolves to any non-public address."""
    try:
        resolve_public(host, port, allow_private=allow_private, resolver=resolver)
    except UnsafeDestinationError:
        return "unsafe_address"
    return None


class GuardedBackend(httpcore.SyncBackend):
    """Connects only to addresses validated in the same call (no second resolution)."""

    def __init__(self, *, allow_private: bool, resolver: Resolver = system_resolver) -> None:
        self.allow_private = allow_private
        self.resolver = resolver

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        try:
            addresses = resolve_public(
                host, port, allow_private=self.allow_private, resolver=self.resolver
            )
        except DestinationError as exc:
            raise httpcore.ConnectError(str(exc)) from exc
        last: Exception | None = None
        for address in addresses:
            try:
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        assert last is not None
        raise last

    def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        raise UnsafeDestinationError("unix sockets are not crawl destinations")


class GuardedTransport(httpx.HTTPTransport):
    """httpx transport whose connection pool uses `GuardedBackend`; TLS verification on."""

    def __init__(self, *, allow_private: bool, resolver: Resolver = system_resolver) -> None:
        super().__init__(verify=True, trust_env=False)
        # Replace the default pool with one that has the same TLS context but a guarded
        # backend. httpx is pinned below 0.30; tests/unit/crawl cover this wiring.
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=True, trust_env=False),
            network_backend=GuardedBackend(allow_private=allow_private, resolver=resolver),
        )
