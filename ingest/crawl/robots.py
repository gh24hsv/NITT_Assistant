"""robots.txt handling per RFC 9309.

- 2xx: parse and obey.
- 4xx (including 404): no restrictions.
- 5xx, network failure or unreachable robots.txt: treat the host as fully disallowed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser


@dataclass(frozen=True)
class RobotsResponse:
    status: int | None  # None = network failure
    body: bytes


class RobotsPolicy:
    """Caches one parsed robots.txt per scheme+host."""

    def __init__(self, fetch: Callable[[str], RobotsResponse], user_agent: str) -> None:
        self._fetch = fetch
        self._agent = user_agent
        self._cache: dict[str, RobotFileParser | bool] = {}  # True = allow all, False = deny all

    @staticmethod
    def robots_url(url: str) -> str:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))

    def _rules(self, url: str) -> RobotFileParser | bool:
        key = self.robots_url(url)
        if key not in self._cache:
            response = self._fetch(key)
            if response.status is not None and 200 <= response.status < 300:
                parser = RobotFileParser()
                parser.parse(response.body.decode("utf-8", errors="replace").splitlines())
                self._cache[key] = parser
            elif response.status is not None and 400 <= response.status < 500:
                self._cache[key] = True
            else:
                self._cache[key] = False
        return self._cache[key]

    def allowed(self, url: str) -> bool:
        rules = self._rules(url)
        if isinstance(rules, bool):
            return rules
        return rules.can_fetch(self._agent, url)

    def crawl_delay(self, url: str) -> float | None:
        rules = self._rules(url)
        if isinstance(rules, bool):
            return None
        delay = rules.crawl_delay(self._agent)
        return float(delay) if delay is not None else None
