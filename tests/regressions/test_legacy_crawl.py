"""Regression tests for legacy crawl defects confirmed by the audit of the earlier chatbot
(docs/design-decisions.md, Background).

Each test asserts the intended behaviour of the new crawler on a local synthetic site that
reproduces the legacy failure's shape (URLs taken from the archived legacy crawl). No test
contacts nitt.edu. Parsing, packing and citation defects are covered by the ingest and
answer-path tests.
"""

from __future__ import annotations

from pathlib import Path

from config.crawl import CategoryRule
from contracts.crawl import FetchOutcome
from tests.crawl_support import Route, Site, crawl, make_policy, page, serve

# Plone action URLs observed in the legacy crawl (pages.jsonl.bak: 373 of 500 rows).
LEGACY_ACTION_PATHS = [
    "/home/administration/cvo/+view",
    "/home/administration/cvo/+search",
    "/home/administration/cvo/+login&subaction=register",
    "/home/administration/cvo/+login",
    "/home/search/",  # indexed by the legacy spider as a content page
]


def test_s1_plone_action_urls_never_become_documents(tmp_path: Path) -> None:
    site = Site()
    site.routes = {"/": page(*LEGACY_ACTION_PATHS, "/home/administration/cvo/")}
    site.routes["/home/administration/cvo/"] = page(text="Chief Vigilance Officer")
    for path in LEGACY_ACTION_PATHS:
        site.routes[path] = page(text="login form")
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
        for path in LEGACY_ACTION_PATHS:
            record = run.by_url(site.url(path))
            assert record.outcome is FetchOutcome.EXCLUDED, path
            assert record.reason == "cms_action", path
            assert site.hits[path] == 0, path
        assert run.by_url(site.url("/home/administration/cvo/")).outcome is FetchOutcome.FETCHED


def test_s2_department_pages_cannot_exhaust_the_budget(tmp_path: Path) -> None:
    """Legacy: 478 of 500 pages were department pages. With a department cap and a weighted
    share per category, every admission page is fetched and departments stay within
    their cap even though they make up most of the site."""
    site = Site()
    departments = [f"/home/academics/departments/d{i}/p{j}/" for i in range(10) for j in range(5)]
    site.routes["/"] = page("/home/academics/departments/", "/home/admissions/")
    site.routes["/home/academics/departments/"] = page(*departments)
    for path in departments:
        site.routes[path] = page(text=path)
    site.routes["/home/admissions/"] = page("/home/admissions/fees/", "/home/admissions/ug/")
    site.routes["/home/admissions/fees/"] = page(text="fee structure")
    site.routes["/home/admissions/ug/"] = page(text="UG admissions")
    categories = (
        CategoryRule(
            name="departments", priority=6, path_keywords=("/departments/",), max_documents=5
        ),
        CategoryRule(name="admissions", priority=1, path_keywords=("admission",)),
    )
    with serve(site):
        run = crawl(make_policy(site, categories=categories, max_documents=15), tmp_path)
    fetched = [r for r in run.records if r.outcome is FetchOutcome.FETCHED]
    by_category = [r.category for r in fetched if r.category != "robots"]
    assert by_category.count("departments") <= 5
    assert {"/home/admissions/fees/", "/home/admissions/ug/"} <= {
        r.canonical_url.removeprefix(site.base) for r in fetched if r.canonical_url
    }
    assert by_category.count("admissions") == 3


def test_pdfs_are_stored_and_unstorable_documents_are_recorded_not_dropped(
    tmp_path: Path,
) -> None:
    """Legacy: PDFs reached the index only through a fragile side path and none were in the
    active index. Every linked document must end in the manifest with an explicit outcome."""
    site = Site()
    pdf = b"%PDF-1.4\nHostel fees even semester 2025-26\n%%EOF"
    site.routes = {
        "/": page("/fees/HOSTEL-FEES.pdf", "/forms/Application.docx", "/fees/missing.pdf"),
        "/fees/HOSTEL-FEES.pdf": Route(pdf, content_type="application/pdf"),
        "/forms/Application.docx": Route(b"PK\x03\x04", content_type="application/force-download"),
    }
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
        u = site.url
    stored = run.by_url(u("/fees/HOSTEL-FEES.pdf"))
    assert stored.outcome is FetchOutcome.FETCHED
    assert stored.sha256 is not None
    assert run.store.read(stored.sha256) == pdf
    docx = run.by_url(u("/forms/Application.docx"))
    assert (docx.outcome, docx.reason) == (FetchOutcome.EXCLUDED, "unsupported_type")
    missing = run.by_url(u("/fees/missing.pdf"))
    assert (missing.outcome, missing.reason) == (FetchOutcome.FAILED, "http_404")
