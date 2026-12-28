"""The HTTP client itself cannot connect to non-public addresses (DNS rebinding included)."""

from __future__ import annotations

import ssl
from pathlib import Path

import httpx
import pytest

from contracts.crawl import FetchOutcome
from ingest.crawl import fetcher as fetcher_module
from ingest.crawl.fetcher import Fetcher
from ingest.crawl.netguard import GuardedBackend, GuardedTransport, UnsafeDestinationError
from tests.crawl_support import Site, make_policy, page, redirect, serve


def _client(resolver: dict[str, list[str]], *, allow_private: bool) -> httpx.Client:
    transport = GuardedTransport(
        allow_private=allow_private, resolver=lambda host, _port: resolver[host]
    )
    return httpx.Client(transport=transport, trust_env=False, timeout=2.0)


def test_connection_uses_only_the_address_it_validated() -> None:
    """The socket goes to the address the guard resolved: 'pinned.test' exists only in the
    guard's resolver, so success proves the client did not resolve the name again."""
    site = Site()
    site.routes = {"/": page(text="pinned")}
    with serve(site):
        port = site.base.rsplit(":", 1)[1]
        with _client({"pinned.test": ["127.0.0.1"]}, allow_private=True) as client:
            response = client.get(f"http://pinned.test:{port}/")
    assert response.status_code == 200
    assert site.hits["/"] == 1


def test_rebinding_to_a_private_address_is_refused_at_connect_time() -> None:
    site = Site()
    site.routes = {"/": page()}
    answers = iter([["93.184.216.34"], ["127.0.0.1"]])  # public at check, private at connect
    resolver = {"rebind.test": next(answers)}
    with serve(site):
        port = site.base.rsplit(":", 1)[1]
        resolver["rebind.test"] = next(answers)
        with (
            _client(resolver, allow_private=False) as client,
            pytest.raises(UnsafeDestinationError),
        ):
            client.get(f"http://rebind.test:{port}/")
    assert sum(site.hits.values()) == 0


@pytest.mark.parametrize(
    "addresses",
    [["127.0.0.1"], ["10.0.0.5"], ["169.254.169.254"], ["::1"], ["93.184.216.34", "10.0.0.5"]],
)
def test_any_non_public_answer_refuses_the_connection(addresses: list[str]) -> None:
    backend = GuardedBackend(allow_private=False, resolver=lambda _h, _p: addresses)
    with pytest.raises(UnsafeDestinationError):
        backend.connect_tcp("host.test", 80)


def test_fetcher_refuses_even_when_the_precheck_is_bypassed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulates the pre-check seeing a public address and the connection a private one."""
    monkeypatch.setattr(fetcher_module, "unsafe_destination", lambda *a, **k: None)
    site = Site()
    site.routes = {"/": page(), "/hop/": redirect("/")}
    with serve(site):
        policy = make_policy(site, allow_private_networks=False)
        with Fetcher.make_client(policy) as client:
            fetcher = Fetcher(policy, client, sleep=lambda _s: None)
            result = fetcher.fetch(site.url("/hop/"), robots=None)
    assert (result.outcome, result.reason) == (FetchOutcome.EXCLUDED, "unsafe_address")
    assert sum(site.hits.values()) == 0


def test_live_client_keeps_tls_verification() -> None:
    transport = GuardedTransport(allow_private=False)
    context = transport._pool._ssl_context
    assert context is not None
    assert context.verify_mode is ssl.CERT_REQUIRED
    assert context.check_hostname is True
    assert isinstance(transport._pool._network_backend, GuardedBackend)
    assert transport._pool._network_backend.allow_private is False
