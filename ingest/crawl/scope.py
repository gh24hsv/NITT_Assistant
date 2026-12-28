"""Host scope: allowlisted, other institutional subdomain (reported only), or external."""

from __future__ import annotations

from enum import StrEnum
from urllib.parse import urlsplit

from config.crawl import CrawlPolicy


class HostClass(StrEnum):
    ALLOWED = "allowed"
    INSTITUTIONAL = "institutional"  # e.g. students.nitt.edu: recorded, not crawled
    EXTERNAL = "external"


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def classify_host(url: str, policy: CrawlPolicy) -> HostClass:
    host = host_of(url)
    if host in policy.allowed_hosts:
        return HostClass.ALLOWED
    domain = policy.institutional_domain
    if host == domain or host.endswith("." + domain):
        return HostClass.INSTITUTIONAL
    return HostClass.EXTERNAL


def upgrade_scheme(canonical_url: str, policy: CrawlPolicy) -> str:
    """Rewrite ``http://`` to ``https://`` for allowlisted hosts on the default port.

    Canonicalisation itself never merges schemes; this is a crawl-policy step. The raw link
    is kept as the record's ``discovered_url``.
    """
    parts = urlsplit(canonical_url)
    if (
        policy.upgrade_http_to_https
        and parts.scheme == "http"
        and parts.port is None
        and host_of(canonical_url) in policy.allowed_hosts
    ):
        return "https" + canonical_url[len("http") :]
    return canonical_url


def category_weight(category: str, policy: CrawlPolicy) -> float:
    for rule in policy.categories:
        if rule.name == category:
            return rule.weight
    return policy.default_weight


def classify_category(url: str, policy: CrawlPolicy) -> tuple[str, int]:
    """Return (category, priority): the first rule, in policy order, with a keyword in the path.

    First match (not lowest priority) so specific rules can be listed before general ones,
    e.g. ``/home/academics/departments/`` is "departments", not "academics".
    """
    path = urlsplit(url).path.lower()
    for rule in policy.categories:
        if any(keyword in path for keyword in rule.path_keywords):
            return rule.name, rule.priority
    return policy.default_category, policy.default_priority
