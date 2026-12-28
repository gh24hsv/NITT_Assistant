"""Crawl policy: scope, budgets and politeness.

Live policies are loaded from TOML files under ``config/crawl/``. They can never allow
private networks; only tests construct a policy with ``allow_private_networks=True``.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator


class CategoryRule(BaseModel):
    """URLs whose path contains a keyword get this category (first matching rule wins).

    ``weight`` is the category's share of fetches relative to the other categories that
    still have queued URLs; ``priority`` only breaks ties (lower first).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    priority: int = Field(ge=0)
    path_keywords: tuple[str, ...]
    max_documents: int | None = Field(default=None, ge=0)  # per-category cap; None = totals only
    weight: float = Field(default=1.0, gt=0)


class CrawlPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_hosts: frozenset[str]
    institutional_domain: str  # discovered subdomains of this are reported, not crawled
    seeds: tuple[str, ...]
    categories: tuple[CategoryRule, ...]
    default_category: str = "other"
    default_priority: int = 8
    default_weight: float = Field(default=1.0, gt=0)
    # Fetch http:// links on allowlisted hosts (default port only) over https.
    upgrade_http_to_https: bool = False

    user_agent: str
    per_host_delay_s: float = Field(ge=0)
    connect_timeout_s: float = Field(gt=0)
    read_timeout_s: float = Field(gt=0)
    max_redirects: int = Field(ge=0)
    max_depth: int = Field(ge=0)
    max_fetches: int = Field(ge=1)
    max_documents: int = Field(ge=1)
    max_total_bytes: int = Field(ge=1)  # downloaded bytes, cumulative across resumes
    max_run_duration_s: float = Field(gt=0)  # wall clock of one invocation
    max_total_duration_s: float = Field(gt=0)  # wall clock summed over all invocations
    max_attempts: int = Field(ge=1)
    backoff_base_s: float = Field(ge=0)
    max_retry_after_s: float = Field(ge=0)

    allowed_media_types: frozenset[str]
    max_response_bytes: dict[str, int]  # per media type
    allow_private_networks: bool = False

    @field_serializer("allowed_hosts", "allowed_media_types")
    def _sorted(self, value: frozenset[str]) -> list[str]:
        return sorted(value)  # deterministic run.json and policy hash

    @model_validator(mode="after")
    def _consistent(self) -> CrawlPolicy:
        missing = self.allowed_media_types - self.max_response_bytes.keys()
        if missing:
            raise ValueError(f"max_response_bytes missing for {sorted(missing)}")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        return self


def policy_sha256(policy: CrawlPolicy) -> str:
    """Hash of the effective policy (canonical JSON), independent of file formatting."""
    canonical = json.dumps(policy.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_policy(path: Path) -> CrawlPolicy:
    """Load a live crawl policy. Private-network access cannot be enabled from a file."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("allow_private_networks"):
        raise ValueError("allow_private_networks is only available to synthetic tests")
    return CrawlPolicy.model_validate(data)
