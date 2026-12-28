from __future__ import annotations

import pytest

from ingest.crawl.canonical import InvalidUrlError, canonicalize, exclusion_reason

CASES = [
    ("HTTPS://WWW.NITT.EDU/home/", "https://www.nitt.edu/home/"),
    ("https://www.nitt.edu:443/home/", "https://www.nitt.edu/home/"),
    ("http://www.nitt.edu:80/", "http://www.nitt.edu/"),
    ("https://www.nitt.edu", "https://www.nitt.edu/"),
    ("https://www.nitt.edu/home//admissions///ug/", "https://www.nitt.edu/home/admissions/ug/"),
    ("https://www.nitt.edu/a/./b/../c/", "https://www.nitt.edu/a/c/"),
    ("https://www.nitt.edu/home/#top", "https://www.nitt.edu/home/"),
    ("https://www.nitt.edu/%7Euser/a%2fb", "https://www.nitt.edu/~user/a%2Fb"),
    ("https://www.nitt.edu/fee structure.pdf", "https://www.nitt.edu/fee%20structure.pdf"),
    ("https://www.nitt.edu/list?b=2&a=1", "https://www.nitt.edu/list?a=1&b=2"),
    ("https://www.nitt.edu/list?a=1&utm_source=x&fbclid=y", "https://www.nitt.edu/list?a=1"),
    ("https://www.nitt.edu/list?page=2", "https://www.nitt.edu/list?page=2"),
    (
        "https://www.nitt.edu/home/+login&subaction=register",
        "https://www.nitt.edu/home/+login&subaction=register",
    ),
]


@pytest.mark.parametrize(("raw", "expected"), CASES)
def test_canonical_form(raw: str, expected: str) -> None:
    assert canonicalize(raw) == expected


@pytest.mark.parametrize(("raw", "_expected"), CASES)
def test_canonicalize_is_idempotent(raw: str, _expected: str) -> None:
    once = canonicalize(raw)
    assert canonicalize(once) == once


def test_distinct_resources_are_never_merged() -> None:
    assert canonicalize("http://www.nitt.edu/") != canonicalize("https://www.nitt.edu/")
    assert canonicalize("https://nitt.edu/") != canonicalize("https://www.nitt.edu/")
    assert canonicalize("https://www.nitt.edu/a") != canonicalize("https://www.nitt.edu/a/")
    assert canonicalize("https://www.nitt.edu/l?p=1") != canonicalize("https://www.nitt.edu/l?p=2")


@pytest.mark.parametrize(
    "raw",
    [
        "mailto:x@nitt.edu",
        "javascript:void(0)",
        "ftp://nitt.edu/x",
        "https:///path",
        "https://user:pw@www.nitt.edu/",
        "https://www.nitt.edu:99999/",
    ],
)
def test_uncrawlable_urls_are_rejected(raw: str) -> None:
    with pytest.raises(InvalidUrlError):
        canonicalize(raw)


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("/home/+login", "cms_action"),
        ("/home/+login&subaction=register", "cms_action"),
        ("/home/news/+view", "cms_action"),
        ("/home/news/+search", "cms_action"),
        ("/home/%2Bview", "cms_action"),
        ("/home/@@search", "cms_action"),
        ("/home/acl_users/credentials_cookie_auth", "cms_action"),
        ("/home/login_form", "cms_action"),
        ("/home/portal_css/x", "cms_action"),
        ("/home/manage_main", "cms_action"),
        ("/search?SearchableText=fee", "cms_action"),
        ("/home/x?came_from=/y", "navigation_query"),
        ("/home/x?ajax_load=1", "navigation_query"),
        ("/images/logo.PNG", "unsupported_type"),
        ("/files/archive.zip", "unsupported_type"),
        ("/home/admissions/", None),
        ("/home/admissions/fee.pdf", None),
        ("/home/academics/edit-guidelines/", None),
        ("/list?page=2", None),
    ],
)
def test_exclusion_reason(path: str, reason: str | None) -> None:
    assert exclusion_reason(canonicalize("https://www.nitt.edu" + path)) == reason
