"""Unit tests: links, robots, net guard, frontier, raw store, manifest, policy, records."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.crawl import CrawlPolicy, load_policy
from contracts.crawl import FetchOutcome, FetchRecord
from ingest.crawl.fetcher import parse_retry_after
from ingest.crawl.frontier import (
    Checkpoint,
    Frontier,
    FrontierItem,
    load_checkpoint,
    save_checkpoint,
)
from ingest.crawl.links import extract_links
from ingest.crawl.manifest import (
    ManifestError,
    ManifestWriter,
    read_manifest,
    repair_tail,
    verify_manifest,
)
from ingest.crawl.netguard import DestinationError, unsafe_destination
from ingest.crawl.rawstore import CorruptObjectError, RawStore, sha256_hex
from ingest.crawl.robots import RobotsPolicy, RobotsResponse
from ingest.crawl.scope import HostClass, classify_category, classify_host, upgrade_scheme

POLICY_DIR = Path(__file__).parents[3] / "config" / "crawl"
LIVE_POLICY = POLICY_DIR / "corpus-2026-12.toml"
PILOT_POLICY = POLICY_DIR / "pilot-2026-12.toml"


# --- links -------------------------------------------------------------------


def test_links_resolve_against_base_and_keep_document_order() -> None:
    html = b"""<html><head><base href="https://www.nitt.edu/home/"></head><body>
    <a href="admissions/">a</a><a href="/abs/">b</a><a href="admissions/">dup</a>
    <a href="mailto:x@y">m</a><a href="javascript:void(0)">j</a><a>no href</a>
    <iframe src="https://www.nitt.edu/frame/"></iframe><area href="../up/">
    </body></html>"""
    assert extract_links(html, "https://www.nitt.edu/elsewhere/page") == [
        "https://www.nitt.edu/home/admissions/",
        "https://www.nitt.edu/abs/",
        "https://www.nitt.edu/frame/",
        "https://www.nitt.edu/up/",
    ]


# --- robots -------------------------------------------------------------------


def _robots(status: int | None, body: bytes = b"") -> tuple[RobotsPolicy, list[str]]:
    calls: list[str] = []

    def fetch(url: str) -> RobotsResponse:
        calls.append(url)
        return RobotsResponse(status, body)

    return RobotsPolicy(fetch, "nitt-test"), calls


def test_robots_2xx_rules_are_obeyed_and_cached() -> None:
    policy, calls = _robots(200, b"User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n")
    assert not policy.allowed("https://www.nitt.edu/private/x")
    assert policy.allowed("https://www.nitt.edu/public/")
    assert policy.crawl_delay("https://www.nitt.edu/") == 3.0
    assert calls == ["https://www.nitt.edu/robots.txt"]


@pytest.mark.parametrize(
    ("status", "allowed"), [(404, True), (403, True), (500, False), (None, False)]
)
def test_robots_status_semantics_rfc9309(status: int | None, allowed: bool) -> None:
    policy, _ = _robots(status)
    assert policy.allowed("https://www.nitt.edu/anything") is allowed


# --- network guard -------------------------------------------------------------


NON_PUBLIC = [
    "127.0.0.1",
    "10.1.2.3",
    "192.168.0.1",
    "169.254.169.254",
    "::1",
    "0.0.0.0",  # noqa: S104 - an address under test, not a bind
    "224.0.0.1",
]


@pytest.mark.parametrize("host", NON_PUBLIC)
def test_non_public_addresses_are_unsafe(host: str) -> None:
    assert unsafe_destination(host, 80, allow_private=False) == "unsafe_address"


def test_public_address_is_safe_and_override_allows_private() -> None:
    assert unsafe_destination("8.8.8.8", 443, allow_private=False) is None
    assert unsafe_destination("127.0.0.1", 80, allow_private=True) is None


def test_ipv4_mapped_ipv6_is_checked_as_ipv4() -> None:
    assert (
        unsafe_destination(
            "h", 80, allow_private=False, resolver=lambda _h, _p: ["::ffff:10.0.0.1"]
        )
        == "unsafe_address"
    )


def test_resolution_failure_is_a_network_error() -> None:
    with pytest.raises(DestinationError):
        unsafe_destination("www.nitt.edu", 443, allow_private=False)  # blocked in tests


# --- retry-after -------------------------------------------------------------


def test_retry_after_accepts_seconds_and_http_dates() -> None:
    now = datetime(2026, 12, 5, 10, 0, 0, tzinfo=UTC)
    assert parse_retry_after("120", now) == 120.0
    assert parse_retry_after("Sat, 05 Dec 2026 10:01:30 GMT", now) == 90.0
    assert parse_retry_after("Sat, 05 Dec 2026 09:00:00 GMT", now) == 0.0  # in the past
    assert parse_retry_after("soon", now) is None
    assert parse_retry_after("", now) is None
    assert parse_retry_after(None, now) is None


# --- frontier ------------------------------------------------------------------


def test_frontier_default_order_and_checkpoint_round_trip(tmp_path: Path) -> None:
    frontier = Frontier()
    frontier.push(6, 1, "u/dept", "u/dept", None, "departments")
    frontier.push(1, 3, "u/fee-deep", "u/fee-deep", None, "fees")
    frontier.push(1, 1, "u/adm-b", "u/adm-b", None, "admissions")
    frontier.push(1, 1, "u/adm-c", "u/adm-c", None, "admissions")
    frontier.seen.update({"u/dept", "u/fee-deep", "u/adm-b", "u/adm-c"})
    save_checkpoint(tmp_path / "cp.json", Checkpoint(7, frontier))
    restored = load_checkpoint(tmp_path / "cp.json")
    assert restored.last_record_id == 7
    assert restored.frontier.seen == frontier.seen
    order = [restored.frontier.pop().url for _ in range(4)]
    assert order == ["u/adm-b", "u/adm-c", "u/fee-deep", "u/dept"]
    assert not list(tmp_path.glob(".checkpoint-*"))


def test_frontier_pops_the_best_ranked_queue_head_and_requeues_unchanged() -> None:
    frontier = Frontier()
    frontier.push(1, 1, "u/n1", "u/n1", "u/", "circulars")
    frontier.push(1, 1, "u/n2", "u/n2", "u/", "circulars")
    frontier.push(2, 2, "u/s1", "u/s1", "u/", "students")
    served = {"circulars": 0, "students": 0}

    def rank(item: FrontierItem) -> tuple[int, int, int]:
        return (served[item.category], item.priority, item.seq)

    first = frontier.pop(rank)
    assert first.url == "u/n1"  # tie on requests: priority decides
    frontier.requeue(first)  # e.g. server backoff: back in place, same sequence number
    assert frontier.pop(rank) is first
    served["circulars"] += 1
    assert frontier.pop(rank).url == "u/s1"  # fewer requests wins over priority
    frontier.discard({"u/n2"})
    assert len(frontier) == 0
    with pytest.raises(IndexError):
        frontier.pop(rank)


# --- raw store -----------------------------------------------------------------


def test_raw_store_round_trip_dedupe_and_corruption(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    sha = store.put(b"hello")
    assert sha == sha256_hex(b"hello")
    assert store.put(b"hello") == sha
    assert store.read(sha) == b"hello"
    store.verify(sha)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files == [store.path_for(sha)]
    store.path_for(sha).write_bytes(b"jello")
    with pytest.raises(CorruptObjectError):
        store.verify(sha)
    with pytest.raises(CorruptObjectError):
        store.read(sha)
    with pytest.raises(CorruptObjectError):
        store.put(b"hello")  # never silently reuses a corrupted object
    with pytest.raises(CorruptObjectError):
        store.verify("0" * 64)


# --- manifest ------------------------------------------------------------------


def _rec(record_id: int, url: str, **extra: object) -> FetchRecord:
    fields: dict[str, object] = {
        "record_id": record_id,
        "run_id": "r",
        "discovered_url": url,
        "discovered_from": None,
        "depth": 0,
        "category": "other",
        "canonical_url": url,
        "outcome": FetchOutcome.EXCLUDED,
        "reason": "external_host",
    }
    fields.update(extra)
    return FetchRecord.model_validate(fields)


def test_manifest_torn_tail_is_detected_and_repaired(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    writer = ManifestWriter(path)
    writer.append(_rec(1, "https://a/"))
    writer.append(_rec(2, "https://b/"))
    with path.open("ab") as handle:
        handle.write(b'{"record_id": 3, "ru')
    with pytest.raises(ManifestError):
        read_manifest(path)
    assert repair_tail(path) is True
    assert [r.record_id for r in read_manifest(path)] == [1, 2]
    assert repair_tail(path) is False


def test_manifest_verification_finds_inconsistencies(tmp_path: Path) -> None:
    store = RawStore(tmp_path)
    sha = store.put(b"page")
    fetched = {
        "outcome": FetchOutcome.FETCHED,
        "reason": None,
        "sha256": sha,
        "fetched_at": datetime.now(UTC),
        "http_status": 200,
        "media_type": "text/html",
        "content_length": 4,
    }
    path = tmp_path / "m.jsonl"
    writer = ManifestWriter(path)
    writer.append(_rec(1, "https://a/", **fetched))
    writer.append(_rec(2, "https://b/"))
    assert verify_manifest(path, store).ok
    writer.append(_rec(2, "https://c/"))  # duplicate id
    writer.append(_rec(5, "https://a/"))  # second record for a URL, gap in ids
    problems = " | ".join(verify_manifest(path, store).problems)
    assert "duplicate record_id 2" in problems
    assert "more than one record for https://a/" in problems
    assert "not contiguous" in problems
    store.path_for(sha).write_bytes(b"evil")
    assert any("corrupted" in p for p in verify_manifest(path, store).problems)


def test_fetch_record_outcome_invariants() -> None:
    with pytest.raises(ValidationError):
        _rec(1, "https://a/", outcome=FetchOutcome.FETCHED, reason=None)  # no bytes
    with pytest.raises(ValidationError):
        _rec(1, "https://a/", reason=None)  # non-fetched record without a reason
    with pytest.raises(ValidationError):
        _rec(1, "https://a/", sha256="0" * 64)  # only fetched records reference bytes
    with pytest.raises(ValidationError):
        _rec(1, "https://a/", fetched_at=datetime(2026, 1, 1))  # naive timestamp


# --- policy --------------------------------------------------------------------


def test_live_policy_loads_and_is_safe() -> None:
    policy = load_policy(LIVE_POLICY)
    assert policy.allowed_hosts == {"www.nitt.edu", "nitt.edu"}
    assert policy.allow_private_networks is False
    assert classify_host("https://www.nitt.edu/", policy) is HostClass.ALLOWED
    assert classify_host("https://nitt.edu/", policy) is HostClass.ALLOWED
    assert classify_host("https://delta.nitt.edu/", policy) is HostClass.INSTITUTIONAL
    assert classify_host("https://notnitt.edu/", policy) is HostClass.EXTERNAL
    assert classify_host("https://www.nitt.edu.evil.org/", policy) is HostClass.EXTERNAL


@pytest.mark.parametrize(
    ("path", "category"),
    [
        ("/home/academics/departments/cse/", "departments"),
        ("/home/academics/departments/cse/admissions/", "departments"),
        ("/home/academics/scholarships/", "scholarships"),
        ("/home/admissions/ug/", "admissions"),
        ("/home/academics/circulars/", "circulars"),
        ("/home/administration/rules/", "regulations"),
        ("/home/students/hostel/", "hostel"),
        ("/home/academics/examinations/", "examinations"),
        ("/home/academics/calendar/", "calendar"),
        ("/home/academics/curriculum/", "academics"),
        ("/home/administration/registrar/", "administration"),
        ("/home/students/facilitiesnservices/", "students"),
        ("/home/about/history/", "other"),
    ],
)
def test_live_policy_categories_first_match_wins(path: str, category: str) -> None:
    policy = load_policy(LIVE_POLICY)
    assert classify_category("https://www.nitt.edu" + path, policy)[0] == category


@pytest.mark.parametrize(
    ("url", "upgraded"),
    [
        ("http://www.nitt.edu/home/notices/a.pdf", "https://www.nitt.edu/home/notices/a.pdf"),
        ("http://nitt.edu/home/?x=1", "https://nitt.edu/home/?x=1"),
        ("https://www.nitt.edu/home/", "https://www.nitt.edu/home/"),
        ("http://www.nitt.edu:8080/home/", "http://www.nitt.edu:8080/home/"),  # explicit port
        ("http://students.nitt.edu/", "http://students.nitt.edu/"),  # not allowlisted
        ("http://example.org/", "http://example.org/"),
    ],
)
def test_live_policy_upgrades_http_only_on_allowlisted_hosts(url: str, upgraded: str) -> None:
    policy = load_policy(LIVE_POLICY)
    assert upgrade_scheme(url, policy) == upgraded
    off = policy.model_copy(update={"upgrade_http_to_https": False})
    assert upgrade_scheme(url, off) == url


def test_pilot_and_expanded_policies_share_scope_and_rules() -> None:
    full, pilot = load_policy(LIVE_POLICY), load_policy(PILOT_POLICY)
    for field in (
        "allowed_hosts",
        "institutional_domain",
        "seeds",
        "user_agent",
        "per_host_delay_s",
        "connect_timeout_s",
        "read_timeout_s",
        "max_redirects",
        "max_depth",
        "max_attempts",
        "backoff_base_s",
        "max_retry_after_s",
        "allowed_media_types",
        "max_response_bytes",
        "allow_private_networks",
        "default_category",
        "default_priority",
        "default_weight",
        "upgrade_http_to_https",
    ):
        assert getattr(full, field) == getattr(pilot, field), field

    def rules(policy: CrawlPolicy) -> list[tuple[str, int, float, tuple[str, ...]]]:
        return [(c.name, c.priority, c.weight, c.path_keywords) for c in policy.categories]

    assert rules(full) == rules(pilot)
    caps = {c.name: c.max_documents for c in pilot.categories if c.max_documents is not None}
    assert caps == {"departments": 150, "other": 100}
    assert (pilot.max_fetches, pilot.max_documents, pilot.max_total_bytes) == (
        1000,
        600,
        750_000_000,
    )
    assert pilot.max_total_duration_s == 3600.0
    for seed in pilot.seeds:
        assert classify_host(seed, pilot) is HostClass.ALLOWED, seed


def test_policy_file_cannot_enable_private_networks(tmp_path: Path) -> None:
    text = LIVE_POLICY.read_text(encoding="utf-8")
    unsafe = tmp_path / "unsafe.toml"
    unsafe.write_text("allow_private_networks = true\n" + text, encoding="utf-8")
    with pytest.raises(ValueError, match="only available to synthetic tests"):
        load_policy(unsafe)


def test_policy_requires_a_size_cap_for_every_media_type() -> None:
    data = load_policy(LIVE_POLICY).model_dump()
    data["allowed_media_types"] = {"text/html", "application/pdf", "text/plain"}
    with pytest.raises(ValidationError, match="max_response_bytes missing"):
        CrawlPolicy.model_validate(data)
