"""Frontier order: seeds first, then a weighted share per category.

Reproduces the pilot r1 defect on a synthetic site: one large priority-1 section (notices)
used the whole document budget and lower-priority seeds were never fetched.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from config.crawl import CategoryRule
from contracts.crawl import FetchOutcome, FetchRecord
from ingest.crawl.fetcher import Fetcher
from ingest.crawl.manifest import read_manifest
from tests.crawl_support import Site, crawl, make_crawler, make_policy, page, serve
from tests.integration.crawl.test_crawl_resume import CrashError, CrashingWriter

NOTICES = [f"/notices/n{i}/" for i in range(40)]
STUDENTS = [f"/students/s{i}/" for i in range(10)]
OFFICES = [f"/administration/o{i}/" for i in range(10)]


def _site() -> Site:
    site = Site()
    site.routes = {
        "/": page("/notices/"),
        "/notices/": page(*NOTICES),
        "/students/": page(*STUDENTS),
        "/administration/": page(*OFFICES),
    }
    for path in NOTICES + STUDENTS + OFFICES:
        site.routes[path] = page(text=path)
    return site


def _categories(notice_weight: float = 1.0) -> tuple[CategoryRule, ...]:
    return (
        CategoryRule(name="circulars", priority=1, path_keywords=("notice",), weight=notice_weight),
        CategoryRule(name="students", priority=2, path_keywords=("/students/",)),
        CategoryRule(name="administration", priority=3, path_keywords=("/administration/",)),
    )


def _fetched(records: list[FetchRecord]) -> list[FetchRecord]:
    return [r for r in records if r.outcome is FetchOutcome.FETCHED and r.category != "robots"]


def test_all_seeds_are_fetched_before_any_discovered_page(tmp_path: Path) -> None:
    site = _site()
    seeds = ("/", "/administration/", "/students/")
    with serve(site):
        policy = make_policy(
            site,
            seeds=tuple(site.url(s) for s in seeds),
            categories=_categories(),
            max_documents=8,
        )
        run = crawl(policy, tmp_path)
    fetched = _fetched(run.records)
    assert [r.canonical_url for r in fetched[:3]] == [site.url(s) for s in seeds]
    assert all(r.depth == 0 for r in fetched[:3])


def test_one_large_section_cannot_starve_the_others(tmp_path: Path) -> None:
    site = _site()
    with serve(site):
        policy = make_policy(
            site,
            seeds=(site.url("/"), site.url("/students/"), site.url("/administration/")),
            categories=_categories(),
            max_documents=33,
        )
        run = crawl(policy, tmp_path)
    assert run.stop_reason == "max_documents"
    counts = Counter(r.category for r in _fetched(run.records))
    # Seeds: "/" (other), /students/ and /administration/. The notices section then catches
    # up and the remaining requests alternate while all three have queued pages.
    assert counts == {"other": 1, "circulars": 11, "students": 11, "administration": 10}


def test_weights_set_each_sections_share(tmp_path: Path) -> None:
    site = _site()
    with serve(site):
        policy = make_policy(
            site,
            seeds=(site.url("/"), site.url("/students/")),
            categories=_categories(notice_weight=3.0),
            max_documents=18,
        )
        run = crawl(policy, tmp_path)
    counts = Counter(r.category for r in _fetched(run.records))
    # After the seeds "/" (other) and /students/: 13 notices to 4 student pages, i.e. 3:1.
    assert counts == {"other": 1, "circulars": 13, "students": 4}


def test_a_drained_section_gives_its_share_to_the_others(tmp_path: Path) -> None:
    site = _site()
    with serve(site):
        policy = make_policy(
            site,
            seeds=(site.url("/"), site.url("/students/")),
            categories=_categories(),
            max_documents=40,
        )
        run = crawl(policy, tmp_path)
    counts = Counter(r.category for r in _fetched(run.records))
    assert counts["students"] == 11  # the seed and all 10 pages
    assert counts == {"other": 1, "students": 11, "circulars": 28}  # the rest went to notices


@pytest.mark.parametrize("crash_after", [3, 9, 20])
def test_resumed_run_keeps_the_same_shares(tmp_path: Path, crash_after: int) -> None:
    site = _site()
    with serve(site):
        policy = make_policy(
            site,
            seeds=(site.url("/"), site.url("/students/"), site.url("/administration/")),
            categories=_categories(),
            max_documents=24,
        )
        reference = crawl(policy, tmp_path / "reference")
        data_dir = tmp_path / "interrupted"
        with Fetcher.make_client(policy) as client:
            crawler = make_crawler(policy, data_dir, client)
            crawler.writer = CrashingWriter(crawler.paths.manifest, crash_after)
            with pytest.raises(CrashError):
                crawler.run()
        with Fetcher.make_client(policy) as client:
            resumed = make_crawler(policy, data_dir, client)
            assert resumed.run() == "max_documents"
    fetched = {r.canonical_url for r in _fetched(read_manifest(resumed.paths.manifest))}
    assert fetched == {r.canonical_url for r in _fetched(reference.records)}
