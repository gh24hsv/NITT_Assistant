"""Synthetic site for crawler tests: a local HTTP server on 127.0.0.1 and a test policy.

Only this module builds a policy with ``allow_private_networks=True`` (the live policy
loader refuses it). Tests never contact nitt.edu.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from config.crawl import CategoryRule, CrawlPolicy
from contracts.crawl import FetchRecord
from ingest.crawl.crawler import Crawler, RunPaths
from ingest.crawl.fetcher import Fetcher
from ingest.crawl.manifest import read_manifest
from ingest.crawl.rawstore import RawStore


@dataclass
class Route:
    body: bytes = b""
    status: int = 200
    content_type: str | None = "text/html; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)
    truncate_to: int | None = None  # declare the full length, send only this many bytes
    omit_length: bool = False  # no Content-Length; body ends when the connection closes
    fail_first: int = 0  # answer 503 this many times before the real response


def page(*links: str, text: str = "") -> Route:
    anchors = "".join(f'<a href="{href}">{href}</a>\n' for href in links)
    return Route(f"<html><body><p>{text}</p>\n{anchors}</body></html>".encode())


def redirect(location: str, status: int = 302) -> Route:
    return Route(status=status, headers={"Location": location}, content_type=None)


class Site:
    def __init__(self) -> None:
        self.routes: dict[str, Route] = {}
        self.hits: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.base = ""

    def url(self, path: str) -> str:
        return self.base + path

    def respond(self, handler: BaseHTTPRequestHandler) -> None:
        path = handler.path
        with self._lock:
            self.hits[path] += 1
            count = self.hits[path]
        route = self.routes.get(path)
        if route is None:
            route = Route(b"not found", status=404, content_type="text/plain")
        elif count <= route.fail_first:
            route = Route(b"busy", status=503, content_type="text/plain", headers=route.headers)
        body = route.body
        handler.send_response(route.status)
        if route.content_type:
            handler.send_header("Content-Type", route.content_type)
        for name, value in route.headers.items():
            handler.send_header(name, value)
        if not route.omit_length:
            handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body if route.truncate_to is None else body[: route.truncate_to])
        handler.wfile.flush()
        handler.close_connection = True


@contextmanager
def serve(site: Site) -> Iterator[Site]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            site.respond(self)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    site.base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield site
    finally:
        server.shutdown()
        server.server_close()


def make_policy(site: Site, **overrides: Any) -> CrawlPolicy:
    values: dict[str, Any] = {
        "allowed_hosts": frozenset({"127.0.0.1"}),
        "institutional_domain": "campus.test",
        "seeds": (site.url("/"),),
        "categories": (
            CategoryRule(name="departments", priority=6, path_keywords=("/departments/",)),
            CategoryRule(name="admissions", priority=1, path_keywords=("admission",)),
        ),
        "user_agent": "nitt-synthetic-test",
        "per_host_delay_s": 0.0,
        "connect_timeout_s": 2.0,
        "read_timeout_s": 2.0,
        "max_redirects": 3,
        "max_depth": 5,
        "max_fetches": 500,
        "max_documents": 500,
        "max_total_bytes": 100_000_000,
        "max_run_duration_s": 600.0,
        "max_total_duration_s": 1200.0,
        "max_attempts": 3,
        "backoff_base_s": 0.0,
        "max_retry_after_s": 0.0,
        "allowed_media_types": frozenset({"text/html", "application/pdf"}),
        "max_response_bytes": {"text/html": 100_000, "application/pdf": 200_000},
        "allow_private_networks": True,
    }
    values.update(overrides)
    return CrawlPolicy(**values)


@dataclass
class CrawlRun:
    stop_reason: str
    paths: RunPaths
    store: RawStore
    sleeps: list[float]

    @property
    def records(self) -> list[FetchRecord]:
        return read_manifest(self.paths.manifest)

    def by_url(self, url: str) -> FetchRecord:
        matches = [r for r in self.records if r.canonical_url == url]
        assert len(matches) == 1, f"{len(matches)} records for {url}"
        return matches[0]


def make_crawler(
    policy: CrawlPolicy,
    data_dir: Path,
    client: httpx.Client,
    *,
    run_id: str = "test-run",
    sleeps: list[float] | None = None,
    clock: Callable[[], float] | None = None,
) -> Crawler:
    sleep_log = sleeps if sleeps is not None else []
    fetcher = Fetcher(policy, client, sleep=sleep_log.append)
    kwargs: dict[str, Any] = {"code_version": ("test", False)}
    if clock is not None:
        kwargs["clock"] = clock
    paths = RunPaths(data_dir / "manifests" / run_id)
    return Crawler(policy, RawStore(data_dir), paths, run_id, fetcher, **kwargs)


def crawl(
    policy: CrawlPolicy,
    data_dir: Path,
    *,
    run_id: str = "test-run",
    clock: Callable[[], float] | None = None,
) -> CrawlRun:
    sleeps: list[float] = []
    with Fetcher.make_client(policy) as client:
        crawler = make_crawler(policy, data_dir, client, run_id=run_id, sleeps=sleeps, clock=clock)
        stop = crawler.run()
    return CrawlRun(stop, crawler.paths, crawler.store, sleeps)
