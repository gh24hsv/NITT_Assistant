"""Extract outgoing links from an HTML page (stdlib parser; honours <base href>)."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

_LINK_ATTRS = {"a": "href", "area": "href", "iframe": "src", "frame": "src"}


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.base: str | None = None
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "base" and values.get("href") and self.base is None:
            self.base = values["href"]
        attr = _LINK_ATTRS.get(tag)
        if attr and values.get(attr):
            self.hrefs.append(str(values[attr]).strip())


def extract_links(html: bytes, page_url: str) -> list[str]:
    """Absolute http(s) URLs linked from the page, in document order, without duplicates."""
    parser = _LinkParser()
    parser.feed(html.decode("utf-8", errors="replace"))
    parser.close()
    base = urljoin(page_url, parser.base) if parser.base else page_url
    seen: set[str] = set()
    links: list[str] = []
    for href in parser.hrefs:
        absolute = urljoin(base, href)
        if urlsplit(absolute).scheme in ("http", "https") and absolute not in seen:
            seen.add(absolute)
            links.append(absolute)
    return links
