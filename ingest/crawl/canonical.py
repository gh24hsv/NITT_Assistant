"""URL canonicalisation and policy exclusions.

`canonicalize` is deterministic and idempotent. It only merges spellings of the same
resource: scheme/host case, default ports, fragments, doubled slashes, dot segments,
percent-encoding case, tracking parameters and query-parameter order. It never drops
meaningful query parameters and never merges http with https or www with the bare host.

`exclusion_reason` decides, from a canonical URL alone, whether policy keeps it out of the
crawl: Plone CMS actions (path segments starting with ``+``, e.g. ``/+view``,
``/+login&subaction=register``), CMS admin/login views, unbounded navigation queries and
unsupported file types.
"""

from __future__ import annotations

import re
from urllib.parse import quote, urlsplit, urlunsplit

_UNRESERVED = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
_PATH_SAFE = _UNRESERVED + "!$&'()*+,;=:@/%"
_QUERY_SAFE = _UNRESERVED + "!$&'()*+,;=:@/?%"
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")

TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "_ga", "_gl"})
TRACKING_PREFIXES = ("utm_",)

# Plone / Zope views that are actions, admin screens or login flows, not content.
CMS_VIEW_SEGMENTS = frozenset(
    {
        "acl_users",
        "createobject",
        "edit",
        "folder_contents",
        "logged_out",
        "login",
        "login_form",
        "logout",
        "mail_password_form",
        "manage",
        "manage_main",
        "manage_workspace",
        "portal_factory",
        "require_login",
        "search",
        "search_rss",
        "sendto_form",
        "sitemap",
    }
)
# Query keys that produce unbounded duplicates or search results.
NAVIGATION_QUERY_KEYS = frozenset(
    {
        "searchabletext",
        "came_from",
        "ajax_load",
        "ajax_include_head",
        "set_language",
        "sort_on",
        "sort_order",
        "subaction",
    }
)
UNSUPPORTED_EXTENSIONS = frozenset(
    {
        "7z",
        "avi",
        "bmp",
        "css",
        "eot",
        "exe",
        "flv",
        "gif",
        "gz",
        "ico",
        "jpeg",
        "jpg",
        "js",
        "m4a",
        "mkv",
        "mov",
        "mp3",
        "mp4",
        "mpeg",
        "ogg",
        "png",
        "rar",
        "svg",
        "tar",
        "tgz",
        "tif",
        "tiff",
        "ttf",
        "wav",
        "webm",
        "webp",
        "wmv",
        "woff",
        "woff2",
        "zip",
    }
)


class InvalidUrlError(ValueError):
    """The URL cannot be crawled at all (unsupported scheme, no host, embedded credentials)."""


def _normalize_percent(text: str, safe: str) -> str:
    """Decode %XX for unreserved characters, upper-case the rest, quote unsafe characters."""

    def fix(match: re.Match[str]) -> str:
        char = chr(int(match.group(1), 16))
        return char if char in _UNRESERVED else "%" + match.group(1).upper()

    return quote(_PCT.sub(fix, text), safe=safe)


def _remove_dot_segments(path: str) -> str:
    """RFC 3986 section 5.2.4."""
    output: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    trailing = path.endswith(("/.", "/.."))
    return "/" + "/".join(output) + ("/" if trailing and output else "")


def _canonical_query(query: str) -> str:
    pairs = []
    for pair in query.split("&"):
        if not pair:
            continue
        key = pair.split("=", 1)[0].lower()
        if key in TRACKING_PARAMS or key.startswith(TRACKING_PREFIXES):
            continue
        pairs.append(_normalize_percent(pair, _QUERY_SAFE))
    return "&".join(sorted(pairs))


def canonicalize(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise InvalidUrlError(f"unsupported scheme {scheme!r}")
    if parts.username is not None or parts.password is not None:
        raise InvalidUrlError("credentials in URL")
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise InvalidUrlError("missing host")
    try:
        host = host.encode("idna").decode("ascii").lower()
        port = parts.port
    except (UnicodeError, ValueError) as exc:
        raise InvalidUrlError(f"bad host or port: {exc}") from exc
    netloc = (
        host if port is None or port == {"http": 80, "https": 443}[scheme] else f"{host}:{port}"
    )

    path = re.sub(r"/{2,}", "/", parts.path or "/")
    path = _remove_dot_segments(path if path.startswith("/") else "/" + path)
    path = _normalize_percent(path, _PATH_SAFE)
    return urlunsplit((scheme, netloc, path, _canonical_query(parts.query), ""))


def exclusion_reason(canonical_url: str) -> str | None:
    """Why policy keeps this canonical URL out of the crawl, or None if it is in scope."""
    parts = urlsplit(canonical_url)
    segments = [s for s in parts.path.split("/") if s]
    for segment in segments:
        if segment.startswith(("+", "%2B", "@@")):
            return "cms_action"
        if segment.lower() in CMS_VIEW_SEGMENTS or segment.lower().startswith("portal_"):
            return "cms_action"
    for pair in parts.query.split("&"):
        if pair and pair.split("=", 1)[0].lower() in NAVIGATION_QUERY_KEYS:
            return "navigation_query"
    if segments and "." in segments[-1]:
        extension = segments[-1].rsplit(".", 1)[1].lower()
        if extension in UNSUPPORTED_EXTENSIONS:
            return "unsupported_type"
    return None
