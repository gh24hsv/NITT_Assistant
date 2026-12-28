"""Display labels for source documents."""

from __future__ import annotations

from urllib.parse import unquote, urlsplit


def source_label(title: str | None, url: str) -> str:
    """Display label: the parsed title, else the file or last path segment of the URL."""
    if title and title.strip():
        return title.strip()
    path = unquote(urlsplit(url).path).rstrip("/")
    name = path.rsplit("/", 1)[-1] or urlsplit(url).netloc
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return " ".join(stem.replace("_", " ").replace("-", " ").split()) or url
