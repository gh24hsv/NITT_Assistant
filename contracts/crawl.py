"""Crawl records shared by the crawler, coverage reporting and later ingest."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FetchOutcome(StrEnum):
    FETCHED = "fetched"  # 2xx response, bytes stored and verified
    EXCLUDED = "excluded"  # out of scope by policy (host, CMS action, media type, size, ...)
    ROBOTS_DISALLOWED = "robots_disallowed"
    FAILED = "failed"  # HTTP error, network error, incomplete body, redirect loop/limit
    # in scope but not fetched: a budget (depth, category cap) or already fetched via a redirect
    SKIPPED = "skipped"


class FetchRecord(BaseModel):
    """One line of a crawl manifest: the terminal outcome for one URL in one run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: int = Field(ge=1)
    run_id: str
    discovered_url: str  # absolute URL as found (href resolved against its page)
    discovered_from: str | None  # canonical URL of the linking page; None for seeds/robots
    depth: int = Field(ge=0)
    category: str
    canonical_url: str | None  # None only when the URL could not be canonicalised
    requested_url: str | None = None
    final_url: str | None = None
    redirect_chain: tuple[str, ...] = ()
    outcome: FetchOutcome
    reason: str | None = None
    fetched_at: datetime | None = None
    http_status: int | None = None
    media_type: str | None = None
    content_length: int | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    etag: str | None = None
    last_modified: str | None = None
    attempts: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _outcome_fields_consistent(self) -> FetchRecord:
        if self.fetched_at is not None and self.fetched_at.tzinfo is None:
            raise ValueError("fetched_at must be timezone-aware")
        if self.outcome is FetchOutcome.FETCHED:
            missing = [
                name
                for name in ("sha256", "fetched_at", "http_status", "media_type", "content_length")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"fetched record lacks {missing}")
        else:
            if self.sha256 is not None:
                raise ValueError("only fetched records reference stored bytes")
            if not self.reason:
                raise ValueError("non-fetched records need a reason")
        return self


class CrawlInvocation(BaseModel):
    """One execution of the crawl command against a run (a fresh start or a resume)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    started_at: datetime
    finished_at: datetime | None = None  # None while running or after a crash
    stop_reason: str | None = None
    code_version: str
    code_dirty: bool
    elapsed_s: float = 0.0


class CrawlRunInfo(BaseModel):
    """Provenance of one crawl run (written to run.json)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    started_at: datetime
    finished_at: datetime | None = None  # set when the latest invocation ends normally
    stop_reason: str | None = None
    code_version: str  # of the first invocation; every invocation is listed below
    code_dirty: bool
    policy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy: dict[str, Any]
    elapsed_s: float = 0.0  # cumulative wall clock over all invocations
    downloaded_bytes: int = 0  # cumulative
    invocations: tuple[CrawlInvocation, ...] = ()
