"""Remove known NITT template regions from HTML before parsing.

Only DOM nodes identified as site template are removed (navigation, header, footer,
breadcrumb, mobile drawer, skip links, scripts and styles). Text is never removed because it
repeats across pages. The selectors were read from the frozen pilot pages; every page in the
development subset has them (docs/experiments/2026-12-05-a6-processing.md).
"""

from __future__ import annotations

from dataclasses import dataclass

from bs4 import BeautifulSoup

TEMPLATE_VERSION = "nitt-template-v1"

TEMPLATE_SELECTORS: tuple[str, ...] = (
    "#cms-breadcrumb",
    ".navigation-wrapper",  # contains header#top and the main menu
    "aside#leftNav",
    "footer#page-footer",
    ".mobile-drawer",
    "a.skip-to-content",
    "script",
    "style",
    "noscript",
)


@dataclass(frozen=True)
class CleanedHtml:
    html: bytes
    title: str | None
    removed: dict[str, int]  # selector -> nodes removed


def strip_template(data: bytes) -> CleanedHtml:
    soup = BeautifulSoup(data, "lxml")
    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else None
    removed: dict[str, int] = {}
    for selector in TEMPLATE_SELECTORS:
        nodes = soup.select(selector)
        for node in nodes:
            node.decompose()
        if nodes:
            removed[selector] = len(nodes)
    return CleanedHtml(str(soup).encode("utf-8"), title or None, removed)
