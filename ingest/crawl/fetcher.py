"""Fetch one URL safely.

Every redirect hop is re-canonicalised and re-checked against the host allowlist, the CMS
exclusions, the network guard and robots.txt. Bodies are streamed with a per-media-type
size cap and checked for completeness against Content-Length. Transient failures (network
errors, 429, 5xx, truncated bodies) are retried with backoff; they are reported as
failures, never as evidence about policy validity (I4). Retry-After (seconds or HTTP-date)
is honoured in full; a wait longer than ``max_retry_after_s`` raises `ServerBackoffError`
so the crawler defers the URL instead of retrying early.

Connections go through `netguard.GuardedTransport`, which pins each socket to an address it
has just validated as public; the pre-check here only gives refusals a precise reason.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit

import httpx

from config.crawl import CrawlPolicy
from contracts.crawl import FetchOutcome
from ingest.crawl.canonical import InvalidUrlError, canonicalize, exclusion_reason
from ingest.crawl.netguard import (
    DestinationError,
    GuardedTransport,
    UnsafeDestinationError,
    unsafe_destination,
)
from ingest.crawl.robots import RobotsPolicy
from ingest.crawl.scope import HostClass, classify_host, host_of

ROBOTS_TXT_MAX_BYTES = 500 * 1024


@dataclass(frozen=True)
class FetchResult:
    requested_url: str
    outcome: FetchOutcome
    reason: str | None = None
    final_url: str | None = None
    redirect_chain: tuple[str, ...] = ()
    http_status: int | None = None
    media_type: str | None = None
    body: bytes | None = None
    etag: str | None = None
    last_modified: str | None = None
    fetched_at: datetime | None = None
    attempts: int = 0


class ServerBackoffError(Exception):
    """The server asked us to wait longer than the policy allows: defer, do not retry now."""

    def __init__(self, url: str, delay_s: float) -> None:
        super().__init__(f"{url}: server requested a {delay_s:.0f} s wait")
        self.url = url
        self.delay_s = delay_s


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds to wait from a Retry-After header: delta-seconds or an HTTP-date (RFC 9110)."""
    if value is None or not value.strip():
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


class _RetryableError(Exception):
    def __init__(self, reason: str, retry_after: float | None = None, status: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after
        self.status = status


@dataclass
class _Terminal:
    result: FetchResult


@dataclass
class Fetcher:
    policy: CrawlPolicy
    client: httpx.Client
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    bytes_downloaded: int = 0
    _last_request: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def make_client(policy: CrawlPolicy) -> httpx.Client:
        return httpx.Client(
            transport=GuardedTransport(allow_private=policy.allow_private_networks),
            follow_redirects=False,
            timeout=httpx.Timeout(policy.read_timeout_s, connect=policy.connect_timeout_s),
            headers={"User-Agent": policy.user_agent, "Accept-Encoding": "identity"},
            trust_env=False,
        )

    def fetch(
        self, url: str, robots: RobotsPolicy | None, *, robots_txt: bool = False
    ) -> FetchResult:
        """Fetch a canonical URL, retrying transient failures up to policy.max_attempts.

        `robots_txt=True` accepts any media type with the RFC 9309 minimum cap (500 KiB).
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                result = self._attempt(url, robots, robots_txt)
                return _with_attempts(result, attempt)
            except _RetryableError as exc:
                if exc.retry_after is not None and exc.retry_after > self.policy.max_retry_after_s:
                    raise ServerBackoffError(url, exc.retry_after) from exc
                if attempt >= self.policy.max_attempts:
                    return FetchResult(
                        requested_url=url,
                        outcome=FetchOutcome.FAILED,
                        reason=exc.reason,
                        http_status=exc.status,
                        attempts=attempt,
                    )
                delay = self.policy.backoff_base_s * 2 ** (attempt - 1)
                if exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)
                self.sleep(delay)

    def _attempt(self, url: str, robots: RobotsPolicy | None, robots_txt: bool) -> FetchResult:
        chain: list[str] = []
        current = url
        for _hop in range(self.policy.max_redirects + 1):
            refusal = self._refuse(current, robots, redirected=bool(chain))
            if refusal is not None:
                return _done(url, chain, current, *refusal)
            self._wait_turn(current, robots)
            try:
                outcome = self._request(url, chain, current, robots_txt)
            except UnsafeDestinationError:
                prefix = "redirect_" if chain else ""
                return _done(url, chain, current, FetchOutcome.EXCLUDED, prefix + "unsafe_address")
            except httpx.TransportError as exc:
                raise _RetryableError(f"network_error:{type(exc).__name__}") from exc
            if isinstance(outcome, _Terminal):
                return outcome.result
            chain.append(current)
            current = outcome
            if current in chain:
                return _done(url, chain, current, FetchOutcome.FAILED, "redirect_loop")
        return _done(url, chain, current, FetchOutcome.FAILED, "redirect_limit")

    def _refuse(
        self, current: str, robots: RobotsPolicy | None, *, redirected: bool
    ) -> tuple[FetchOutcome, str] | None:
        prefix = "redirect_" if redirected else ""
        if classify_host(current, self.policy) is not HostClass.ALLOWED:
            return FetchOutcome.EXCLUDED, prefix + "host_not_allowed"
        reason = exclusion_reason(current)
        if reason is not None:
            return FetchOutcome.EXCLUDED, prefix + reason
        parts = urlsplit(current)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        try:
            unsafe = unsafe_destination(
                host_of(current), port, allow_private=self.policy.allow_private_networks
            )
        except DestinationError as exc:
            raise _RetryableError("network_error:dns") from exc
        if unsafe is not None:
            return FetchOutcome.EXCLUDED, prefix + unsafe
        if robots is not None and not robots.allowed(current):
            return FetchOutcome.ROBOTS_DISALLOWED, prefix + "robots_txt"
        return None

    def _wait_turn(self, url: str, robots: RobotsPolicy | None) -> None:
        host = host_of(url)
        delay = self.policy.per_host_delay_s
        if robots is not None:
            delay = max(delay, robots.crawl_delay(url) or 0.0)
        last = self._last_request.get(host)
        if last is not None:
            wait = delay - (self.clock() - last)
            if wait > 0:
                self.sleep(wait)
        self._last_request[host] = self.clock()

    def _request(
        self, url: str, chain: list[str], current: str, robots_txt: bool
    ) -> _Terminal | str:
        """One HTTP request. Returns a terminal result or the next (canonical) redirect URL."""
        with self.client.stream("GET", current) as response:
            status = response.status_code
            if 300 <= status < 400 and status != 304:
                location = response.headers.get("location")
                if not location:
                    return _Terminal(
                        _done(
                            url,
                            chain,
                            current,
                            FetchOutcome.FAILED,
                            "redirect_without_location",
                            status,
                        )
                    )
                try:
                    return canonicalize(urljoin(current, location))
                except InvalidUrlError:
                    return _Terminal(
                        _done(
                            url,
                            chain,
                            current,
                            FetchOutcome.EXCLUDED,
                            "redirect_invalid_url",
                            status,
                        )
                    )
            if status == 429 or status >= 500:
                raise _RetryableError(
                    f"http_{status}", parse_retry_after(response.headers.get("retry-after")), status
                )
            if not 200 <= status < 300:
                return _Terminal(
                    _done(url, chain, current, FetchOutcome.FAILED, f"http_{status}", status)
                )
            return _Terminal(self._read_body(url, chain, current, response, robots_txt))

    def _read_body(
        self, url: str, chain: list[str], current: str, response: httpx.Response, robots_txt: bool
    ) -> FetchResult:
        status = response.status_code
        media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if robots_txt:
            cap = ROBOTS_TXT_MAX_BYTES
            media_type = media_type or "text/plain"
        elif media_type not in self.policy.allowed_media_types:
            return _done(
                url,
                chain,
                current,
                FetchOutcome.EXCLUDED,
                "unsupported_type",
                status,
                media_type or None,
            )
        else:
            cap = self.policy.max_response_bytes[media_type]
        declared = response.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > cap:
            return _done(
                url, chain, current, FetchOutcome.EXCLUDED, "too_large", status, media_type
            )
        body = bytearray()
        try:
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > cap:
                    self.bytes_downloaded += response.num_bytes_downloaded
                    return _done(
                        url, chain, current, FetchOutcome.EXCLUDED, "too_large", status, media_type
                    )
        except httpx.TransportError as exc:
            self.bytes_downloaded += response.num_bytes_downloaded
            raise _RetryableError("incomplete_body") from exc
        self.bytes_downloaded += response.num_bytes_downloaded
        if (
            declared is not None
            and declared.isdigit()
            and (response.num_bytes_downloaded != int(declared))
        ):
            raise _RetryableError("incomplete_body")
        return FetchResult(
            requested_url=url,
            outcome=FetchOutcome.FETCHED,
            final_url=current,
            redirect_chain=tuple(chain),
            http_status=status,
            media_type=media_type,
            body=bytes(body),
            etag=response.headers.get("etag"),
            last_modified=response.headers.get("last-modified"),
            fetched_at=datetime.now(UTC),
        )


def _done(
    url: str,
    chain: list[str],
    current: str,
    outcome: FetchOutcome,
    reason: str,
    status: int | None = None,
    media_type: str | None = None,
) -> FetchResult:
    return FetchResult(
        requested_url=url,
        outcome=outcome,
        reason=reason,
        final_url=current,
        redirect_chain=tuple(chain),
        http_status=status,
        media_type=media_type,
    )


def _with_attempts(result: FetchResult, attempts: int) -> FetchResult:
    return replace(result, attempts=attempts)
