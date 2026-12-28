"""Budgets, size caps, truncation, retries and storage dedupe on a synthetic site."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

from config.crawl import CategoryRule
from contracts.crawl import CrawlRunInfo, FetchOutcome
from ingest.crawl.rawstore import sha256_hex
from tests.crawl_support import Route, Site, crawl, make_policy, page, serve


def _chain_site(length: int) -> Site:
    """/ -> /p1/ -> /p2/ -> ... -> /p<length>/"""
    site = Site()
    site.routes["/"] = page("/p1/")
    for i in range(1, length + 1):
        site.routes[f"/p{i}/"] = page(f"/p{i + 1}/", text="x" * 200)
    return site


def test_depth_budget_records_skipped_urls(tmp_path: Path) -> None:
    site = _chain_site(6)
    with serve(site):
        run = crawl(make_policy(site, max_depth=2), tmp_path)
        u = site.url
    assert run.stop_reason == "frontier_exhausted"
    assert run.by_url(u("/p2/")).outcome is FetchOutcome.FETCHED
    skipped = run.by_url(u("/p3/"))
    assert (skipped.outcome, skipped.reason, skipped.depth) == (
        FetchOutcome.SKIPPED,
        "depth_limit",
        3,
    )
    assert site.hits["/p3/"] == 0


def test_fetch_budget_stops_the_run(tmp_path: Path) -> None:
    site = _chain_site(10)
    with serve(site):
        run = crawl(make_policy(site, max_fetches=4), tmp_path)
    assert run.stop_reason == "max_fetches"
    assert sum(site.hits.values()) == 4  # robots.txt + 3 pages


def test_document_budget_stops_the_run(tmp_path: Path) -> None:
    site = _chain_site(10)
    with serve(site):
        run = crawl(make_policy(site, max_documents=3), tmp_path)
    fetched = [
        r for r in run.records if r.outcome is FetchOutcome.FETCHED and r.category != "robots"
    ]
    assert run.stop_reason == "max_documents"
    assert len(fetched) == 3


def test_byte_budget_stops_the_run(tmp_path: Path) -> None:
    site = _chain_site(10)
    with serve(site):
        run = crawl(make_policy(site, max_total_bytes=700), tmp_path)
    assert run.stop_reason == "max_total_bytes"
    assert site.hits["/p10/"] == 0


def test_run_duration_budget_stops_one_invocation(tmp_path: Path) -> None:
    site = _chain_site(10)
    ticks = itertools.count()
    with serve(site):
        run = crawl(
            make_policy(site, max_run_duration_s=5.0), tmp_path, clock=lambda: float(next(ticks))
        )
    assert run.stop_reason == "max_run_duration"
    assert site.hits["/p10/"] == 0


def test_total_duration_is_cumulative_across_resumes(tmp_path: Path) -> None:
    site = _chain_site(30)
    ticks = itertools.count()
    clock = lambda: float(next(ticks))  # noqa: E731 - one tick per budget check
    with serve(site):
        policy = make_policy(site, max_run_duration_s=6.0, max_total_duration_s=10.0)
        first = crawl(policy, tmp_path, clock=clock)
        assert first.stop_reason == "max_run_duration"
        second = crawl(policy, tmp_path, clock=clock)
        assert second.stop_reason == "max_total_duration"  # not reset by the resume
        third = crawl(policy, tmp_path, clock=clock)
        assert third.stop_reason == "max_total_duration"
        fetched_before = len(second.records)
        assert len(third.records) == fetched_before  # nothing more was fetched
    info = CrawlRunInfo.model_validate_json(first.paths.run_info.read_text())
    assert len(info.invocations) == 3
    assert info.elapsed_s >= 10.0
    assert [i.stop_reason for i in info.invocations] == [
        "max_run_duration",
        "max_total_duration",
        "max_total_duration",
    ]


def test_byte_budget_is_cumulative_across_resumes(tmp_path: Path) -> None:
    site = _chain_site(10)
    with serve(site):
        policy = make_policy(site, max_total_bytes=700)
        first = crawl(policy, tmp_path)
        hits_after_first = sum(site.hits.values())
        second = crawl(policy, tmp_path)
    assert first.stop_reason == second.stop_reason == "max_total_bytes"
    assert sum(site.hits.values()) == hits_after_first


def test_category_cap_skips_without_fetching(tmp_path: Path) -> None:
    site = Site()
    site.routes = {"/": page(*(f"/departments/d{i}/" for i in range(5)), "/admission/")}
    for i in range(5):
        site.routes[f"/departments/d{i}/"] = page(text=str(i))
    site.routes["/admission/"] = page()
    categories = (
        CategoryRule(
            name="departments", priority=6, path_keywords=("/departments/",), max_documents=2
        ),
        CategoryRule(name="admissions", priority=1, path_keywords=("admission",)),
    )
    with serve(site):
        run = crawl(make_policy(site, categories=categories), tmp_path)
    dept = [r for r in run.records if r.category == "departments"]
    assert sum(r.outcome is FetchOutcome.FETCHED for r in dept) == 2
    assert sum(r.reason == "category_cap" for r in dept) == 3
    # equal weights and request counts: priority breaks the tie
    fetched_order = [r.category for r in run.records if r.outcome is FetchOutcome.FETCHED]
    assert fetched_order.index("admissions") < fetched_order.index("departments")


def test_oversized_responses_are_excluded(tmp_path: Path) -> None:
    site = Site()
    big = b"<html>" + b"x" * 2_000 + b"</html>"
    site.routes = {
        "/": page("/declared/", "/streamed/"),
        "/declared/": Route(big),
        "/streamed/": Route(big, omit_length=True),
    }
    policy_caps = {"text/html": 1_000, "application/pdf": 1_000}
    with serve(site):
        site.routes["/"] = page("/declared/", "/streamed/")
        run = crawl(make_policy(site, max_response_bytes=policy_caps), tmp_path)
        u = site.url
    for path in ("/declared/", "/streamed/"):
        record = run.by_url(u(path))
        assert (record.outcome, record.reason) == (FetchOutcome.EXCLUDED, "too_large")
        assert record.sha256 is None


def test_truncated_body_is_retried_then_failed(tmp_path: Path) -> None:
    site = Site()
    site.routes = {"/": page("/cut/"), "/cut/": Route(b"<html>" + b"y" * 500, truncate_to=40)}
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    cut = run.by_url(site.url("/cut/"))
    assert (cut.outcome, cut.reason, cut.attempts) == (FetchOutcome.FAILED, "incomplete_body", 3)
    assert site.hits["/cut/"] == 3
    assert cut.sha256 is None


def test_transient_errors_are_retried_with_backoff(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/": page("/flaky/", "/down/", "/slow/", "/dated/"),
        "/flaky/": Route(b"<html>ok</html>", fail_first=2),
        "/down/": Route(b"", fail_first=99),
        "/slow/": Route(b"<html>ok</html>", fail_first=1, headers={"Retry-After": "20"}),
        "/dated/": Route(
            b"<html>ok</html>",
            fail_first=1,
            headers={
                "Retry-After": format_datetime(
                    datetime.now(UTC) + timedelta(seconds=25), usegmt=True
                )
            },
        ),
    }
    with serve(site):
        run = crawl(make_policy(site, backoff_base_s=2.0, max_retry_after_s=30.0), tmp_path)
        u = site.url
    flaky = run.by_url(u("/flaky/"))
    assert (flaky.outcome, flaky.attempts) == (FetchOutcome.FETCHED, 3)
    down = run.by_url(u("/down/"))
    assert (down.outcome, down.reason, down.http_status, down.attempts) == (
        FetchOutcome.FAILED,
        "http_503",
        503,
        3,
    )
    assert run.by_url(u("/slow/")).outcome is FetchOutcome.FETCHED
    assert run.by_url(u("/dated/")).outcome is FetchOutcome.FETCHED
    assert run.sleeps.count(2.0) >= 2
    assert 4.0 in run.sleeps  # exponential backoff
    assert 20.0 in run.sleeps  # integer Retry-After honoured in full
    assert any(20.0 <= s <= 25.0 for s in run.sleeps if s != 20.0)  # HTTP-date Retry-After


def test_retry_after_beyond_the_limit_defers_instead_of_retrying(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/": page("/a/", "/busy/", "/b/"),
        "/a/": page(),
        "/b/": page(),
        "/busy/": Route(b"<html>later</html>", fail_first=1, headers={"Retry-After": "3600"}),
    }
    with serve(site):
        policy = make_policy(site, max_retry_after_s=30.0)
        first = crawl(policy, tmp_path)
        assert first.stop_reason == "server_backoff"
        assert site.hits["/busy/"] == 1  # not retried early
        assert not any(r.canonical_url == site.url("/busy/") for r in first.records)
        assert all(s <= 30.0 for s in first.sleeps)
        second = crawl(policy, tmp_path)  # a later resume picks the deferred URL up
    assert second.stop_reason == "frontier_exhausted"
    assert second.by_url(site.url("/busy/")).outcome is FetchOutcome.FETCHED


def test_identical_bytes_share_one_object_and_near_duplicates_do_not(tmp_path: Path) -> None:
    site = Site()
    same = b"<html><body>Fee schedule 2026</body></html>"
    near = b"<html><body>Fee schedule 2027</body></html>"
    site.routes = {"/": page("/a/", "/b/", "/c/"), "/a/": Route(same), "/b/": Route(same)}
    site.routes["/c/"] = Route(near)
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
        u = site.url
    a, b, c = (run.by_url(u(p)) for p in ("/a/", "/b/", "/c/"))
    assert a.sha256 == b.sha256 == sha256_hex(same)
    assert c.sha256 == sha256_hex(near) != a.sha256
    objects = [p for p in run.store.root.rglob("*") if p.is_file()]
    shas = {r.sha256 for r in run.records if r.sha256}
    assert {p.name for p in objects} == shas  # one file per distinct content, no temp files
