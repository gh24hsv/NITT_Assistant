"""Crawler scope, exclusions, redirects, robots and network safety on a synthetic site."""

from __future__ import annotations

from pathlib import Path

from contracts.crawl import FetchOutcome
from ingest.crawl.coverage import build_report
from ingest.crawl.manifest import verify_manifest
from tests.crawl_support import Route, Site, crawl, make_policy, page, redirect, serve


def test_every_discovered_url_gets_one_terminal_record(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/": page(
            "/a/",
            "/a/",  # duplicate link
            "/a//b/",  # doubled slash -> /a/b/
            "/a/b/#section",  # fragment -> /a/b/
            "/home/+login",
            "/home/+login&subaction=register",
            "/news/+view",
            "/news/acl_users/x",
            "/find?SearchableText=fees",
            "/logo.png",
            "/doc.pdf",
            "/missing/",
            "/notes.txt",
            "https://example.org/elsewhere",
            "http://students.campus.test/portal",
            "mailto:office@campus.test",
            "javascript:void(0)",
            "http://user:pw@127.0.0.1/secret",
        ),
        "/a/": page("/"),
        "/a/b/": page(),
        "/doc.pdf": Route(b"%PDF-1.4 synthetic", content_type="application/pdf"),
        "/notes.txt": Route(b"plain", content_type="text/plain"),
    }
    with serve(site):
        policy = make_policy(site)
        run = crawl(policy, tmp_path)
        u = site.url

        assert run.stop_reason == "frontier_exhausted"
        assert run.by_url(u("/")).outcome is FetchOutcome.FETCHED
        assert run.by_url(u("/a/")).outcome is FetchOutcome.FETCHED
        assert run.by_url(u("/a/b/")).outcome is FetchOutcome.FETCHED
        assert site.hits["/a/b/"] == 1
        assert site.hits["/a/"] == 1
        for path in ("/home/+login", "/news/+view", "/news/acl_users/x"):
            assert run.by_url(u(path)).reason == "cms_action"
        assert run.by_url(u("/home/+login&subaction=register")).reason == "cms_action"
        assert run.by_url(u("/find?SearchableText=fees")).reason == "navigation_query"
        assert run.by_url(u("/logo.png")).reason == "unsupported_type"
        pdf = run.by_url(u("/doc.pdf"))
        assert pdf.outcome is FetchOutcome.FETCHED
        assert pdf.media_type == "application/pdf"
        missing = run.by_url(u("/missing/"))
        assert (missing.outcome, missing.reason) == (FetchOutcome.FAILED, "http_404")
        notes = run.by_url(u("/notes.txt"))
        assert (notes.outcome, notes.reason) == (FetchOutcome.EXCLUDED, "unsupported_type")
        assert run.by_url("https://example.org/elsewhere").reason == "external_host"
        assert run.by_url("http://students.campus.test/portal").reason == "host_not_allowed"
        invalid = [r for r in run.records if r.reason == "invalid_url"]
        assert {r.discovered_url for r in invalid} == {"http://user:pw@127.0.0.1/secret"}
        for path in ("/home/+login", "/news/+view", "/logo.png", "/find"):
            assert not any(hit.startswith(path) for hit in site.hits)

        report = verify_manifest(run.paths.manifest, run.store)
        assert report.ok, report.problems
        coverage = build_report(run.paths)
        assert coverage["excluded_subdomains"] == {"students.campus.test": 1}
        assert coverage["documents_fetched"] == 4


def test_crawl_loop_terminates_with_each_page_fetched_once(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/": page("/a/"),
        "/a/": page("/b/", "/a/?utm_source=mail"),
        "/b/": page("/a/", "/", "/./b/../a/"),
    }
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    assert run.stop_reason == "frontier_exhausted"
    assert site.hits == {"/robots.txt": 1, "/": 1, "/a/": 1, "/b/": 1}


def test_meaningful_query_parameters_are_distinct_pages(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/": page("/list?page=1", "/list?page=2", "/list?page=1&utm_medium=x"),
        "/list?page=1": page(text="one"),
        "/list?page=2": page(text="two"),
    }
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    assert site.hits["/list?page=1"] == 1
    assert site.hits["/list?page=2"] == 1
    assert run.by_url(site.url("/list?page=2")).outcome is FetchOutcome.FETCHED


def test_redirects_are_followed_and_rechecked_every_hop(tmp_path: Path) -> None:
    site = Site()
    with serve(site):
        site.routes = {
            "/": page("/old/", "/new/", "/away/", "/loop1/", "/far1/", "/to-action/"),
            "/old/": redirect("/new/", 301),
            "/new/": page(text="new"),
            "/away/": redirect(f"http://localhost:{site.base.rsplit(':', 1)[1]}/new/"),
            "/loop1/": redirect("/loop2/"),
            "/loop2/": redirect("/loop1/"),
            "/far1/": redirect("/far2/"),
            "/far2/": redirect("/far3/"),
            "/far3/": redirect("/far4/"),
            "/far4/": redirect("/far5/"),
            "/far5/": page(),
            "/to-action/": redirect("/x/+login"),
        }
        run = crawl(make_policy(site, max_redirects=3), tmp_path)
        u = site.url

    old = run.by_url(u("/old/"))
    assert old.outcome is FetchOutcome.FETCHED
    assert old.final_url == u("/new/")
    assert old.redirect_chain == (u("/old/"),)
    assert site.hits["/new/"] == 1  # the redirect target is not fetched a second time
    away = run.by_url(u("/away/"))
    assert (away.outcome, away.reason) == (FetchOutcome.EXCLUDED, "redirect_host_not_allowed")
    loop = run.by_url(u("/loop1/"))
    assert (loop.outcome, loop.reason) == (FetchOutcome.FAILED, "redirect_loop")
    far = run.by_url(u("/far1/"))
    assert (far.outcome, far.reason) == (FetchOutcome.FAILED, "redirect_limit")
    assert site.hits["/far5/"] == 0
    action = run.by_url(u("/to-action/"))
    assert (action.outcome, action.reason) == (FetchOutcome.EXCLUDED, "redirect_cms_action")
    assert site.hits["/x/+login"] == 0


def test_robots_txt_disallow_is_obeyed(tmp_path: Path) -> None:
    site = Site()
    site.routes = {
        "/robots.txt": Route(b"User-agent: *\nDisallow: /private/\n", content_type="text/plain"),
        "/": page("/private/x", "/public/"),
        "/public/": page(),
        "/private/x": page(),
    }
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
        u = site.url
    private = run.by_url(u("/private/x"))
    assert (private.outcome, private.reason) == (FetchOutcome.ROBOTS_DISALLOWED, "robots_txt")
    assert site.hits["/private/x"] == 0
    assert run.by_url(u("/public/")).outcome is FetchOutcome.FETCHED
    assert run.by_url(u("/robots.txt")).category == "robots"


def test_unreachable_robots_txt_disallows_the_host(tmp_path: Path) -> None:
    site = Site()
    site.routes = {"/robots.txt": Route(b"", status=503, content_type="text/plain"), "/": page()}
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    assert run.by_url(site.url("/")).outcome is FetchOutcome.ROBOTS_DISALLOWED
    assert site.hits["/"] == 0
    assert site.hits["/robots.txt"] == 3  # retried, then treated as "disallow all"


def test_private_addresses_are_refused_without_the_test_override(tmp_path: Path) -> None:
    site = Site()
    site.routes = {"/": page("/a/")}
    with serve(site):
        run = crawl(make_policy(site, allow_private_networks=False), tmp_path)
    seed = run.by_url(site.url("/"))
    assert (seed.outcome, seed.reason) == (FetchOutcome.EXCLUDED, "unsafe_address")
    assert sum(site.hits.values()) == 0  # not even robots.txt was requested
