"""Crawl orchestration: frontier → fetch → store → manifest → checkpoint.

Every URL the crawler meets gets exactly one terminal manifest record: fetched, excluded,
robots_disallowed, failed or skipped. A run can be interrupted at any point and resumed:

- the manifest is append-only and its torn tail (if any) is repaired;
- the checkpoint (frontier + seen set) is written after every fetch;
- on resume, anything already recorded is dropped from the frontier, and links of pages
  fetched after the last checkpoint are re-extracted from their stored bytes.

Order: seeds first; then, among categories with queued URLs, the one with the
fewest fetch requests relative to its weight (ties: priority, depth, discovery order).
URLs of a category that reached its cap, and queued redirect targets already fetched, are
recorded as skipped (no request) ahead of everything else.

Budgets: fetches, stored documents, per-category documents, depth, downloaded bytes,
wall clock per invocation and wall clock summed over all invocations. Fetch, document,
byte and total-time budgets are cumulative across resumes (counters persist in the
checkpoint). Each invocation and its stop reason are written to run.json.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from config.crawl import CrawlPolicy, policy_sha256
from contracts.crawl import CrawlInvocation, CrawlRunInfo, FetchOutcome, FetchRecord
from ingest.crawl.canonical import InvalidUrlError, canonicalize, exclusion_reason
from ingest.crawl.fetcher import Fetcher, FetchResult, ServerBackoffError
from ingest.crawl.frontier import (
    Checkpoint,
    Frontier,
    FrontierItem,
    atomic_write_text,
    load_checkpoint,
    save_checkpoint,
)
from ingest.crawl.links import extract_links
from ingest.crawl.manifest import ManifestWriter, read_manifest, repair_tail
from ingest.crawl.rawstore import RawStore
from ingest.crawl.robots import RobotsPolicy, RobotsResponse
from ingest.crawl.scope import (
    HostClass,
    category_weight,
    classify_category,
    classify_host,
    upgrade_scheme,
)

ROBOTS_CATEGORY = "robots"


class PolicyMismatchError(ValueError):
    """A run cannot be resumed under a different crawl policy."""


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path

    @property
    def manifest(self) -> Path:
        return self.run_dir / "manifest.jsonl"

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "checkpoint.json"

    @property
    def run_info(self) -> Path:
        return self.run_dir / "run.json"


def record_key(record: FetchRecord) -> str:
    return record.canonical_url or f"raw:{record.discovered_url}"


class Crawler:
    def __init__(
        self,
        policy: CrawlPolicy,
        store: RawStore,
        paths: RunPaths,
        run_id: str,
        fetcher: Fetcher,
        *,
        code_version: tuple[str, bool] = ("unknown", True),
        clock: Callable[[], float] = time.monotonic,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.policy = policy
        self.store = store
        self.paths = paths
        self.run_id = run_id
        self.fetcher = fetcher
        self.code_version = code_version
        self.clock = clock
        self.writer = ManifestWriter(paths.manifest)
        self.robots = RobotsPolicy(self._fetch_robots, policy.user_agent)
        self.records: dict[str, FetchRecord] = {}
        self.next_id = 1
        self.frontier = Frontier()
        self.fetch_calls = 0
        self.documents = 0
        self.prior_elapsed = 0.0  # cumulative from earlier invocations
        self.prior_bytes = 0
        self.started = 0.0
        self.backoff: ServerBackoffError | None = None
        self.progress = progress
        self.category_docs: Counter[str] = Counter()
        self.category_requests: Counter[str] = Counter()  # fetch requests per category
        self.redirect_targets: set[str] = set()  # final URLs already fetched via a redirect

    # --- public -------------------------------------------------------------

    def run(self) -> str:
        self.started = self.clock()
        info = self._start()
        stop_reason = "frontier_exhausted"
        while True:
            budget_stop = self._budget_stop()
            if budget_stop is not None:
                stop_reason = budget_stop
                break
            if not self.frontier:
                break
            item = self.frontier.pop(self._rank)
            if item.url in self.records:
                continue
            try:
                self._process(item)
            except ServerBackoffError as exc:
                # The server asked for a longer wait than the policy allows: keep the item
                # queued for a later resume instead of retrying early or recording a failure.
                self.frontier.requeue(item)
                self.backoff = exc
                stop_reason = "server_backoff"
                break
            self._checkpoint()
            if self.progress is not None and self.next_id % 50 == 0:
                self.progress(
                    f"records={self.next_id - 1} fetches={self.fetch_calls} "
                    f"documents={self.documents} bytes={self._downloaded()} "
                    f"elapsed={self._elapsed():.0f}s queued={len(self.frontier)}"
                )
        self._checkpoint()
        self._finish(info, stop_reason)
        return stop_reason

    # --- start / resume / finish ----------------------------------------------

    def _elapsed(self) -> float:
        return self.prior_elapsed + (self.clock() - self.started)

    def _downloaded(self) -> int:
        return self.prior_bytes + self.fetcher.bytes_downloaded

    def _checkpoint(self) -> None:
        save_checkpoint(
            self.paths.checkpoint,
            Checkpoint(self.next_id - 1, self.frontier, self._elapsed(), self._downloaded()),
        )

    def _start(self) -> CrawlRunInfo:
        self.paths.run_dir.mkdir(parents=True, exist_ok=True)
        invocation = CrawlInvocation(
            started_at=datetime.now(UTC),
            code_version=self.code_version[0],
            code_dirty=self.code_version[1],
        )
        resumed = self.paths.manifest.exists() or self.paths.checkpoint.exists()
        if resumed:
            info = CrawlRunInfo.model_validate_json(self.paths.run_info.read_text("utf-8"))
            if info.policy_sha256 != policy_sha256(self.policy):
                raise PolicyMismatchError(
                    f"run {info.run_id} was started with a different crawl policy; use a new run id"
                )
            self.prior_elapsed, self.prior_bytes = info.elapsed_s, info.downloaded_bytes
            self._resume()
            info = info.model_copy(
                update={
                    "finished_at": None,
                    "stop_reason": None,
                    "invocations": (*info.invocations, invocation),
                }
            )
        else:
            info = CrawlRunInfo(
                run_id=self.run_id,
                started_at=invocation.started_at,
                code_version=self.code_version[0],
                code_dirty=self.code_version[1],
                policy_sha256=policy_sha256(self.policy),
                policy=self.policy.model_dump(mode="json"),
                invocations=(invocation,),
            )
            for seed in self.policy.seeds:
                self._admit(seed, discovered_from=None, depth=0)
        atomic_write_text(self.paths.run_info, info.model_dump_json(indent=2))
        return info

    def _finish(self, info: CrawlRunInfo, stop_reason: str) -> None:
        now = datetime.now(UTC)
        last = info.invocations[-1].model_copy(
            update={
                "finished_at": now,
                "stop_reason": stop_reason,
                "elapsed_s": self.clock() - self.started,
            }
        )
        finished = info.model_copy(
            update={
                "finished_at": now,
                "stop_reason": stop_reason,
                "elapsed_s": self._elapsed(),
                "downloaded_bytes": self._downloaded(),
                "invocations": (*info.invocations[:-1], last),
            }
        )
        atomic_write_text(self.paths.run_info, finished.model_dump_json(indent=2))

    def _resume(self) -> None:
        repair_tail(self.paths.manifest)
        for record in read_manifest(self.paths.manifest):
            self._remember(record)
        last_checkpointed = 0
        has_checkpoint = self.paths.checkpoint.exists()
        if has_checkpoint:
            checkpoint = load_checkpoint(self.paths.checkpoint)
            self.frontier = checkpoint.frontier
            last_checkpointed = checkpoint.last_record_id
            # The checkpoint is written after every item, so it is the authoritative
            # cumulative total even when the previous invocation crashed.
            self.prior_elapsed = checkpoint.elapsed_s
            self.prior_bytes = checkpoint.bytes_downloaded
        self.frontier.seen |= set(self.records)
        self.frontier.discard(set(self.records))
        if not has_checkpoint:
            for seed in self.policy.seeds:
                self._admit(seed, discovered_from=None, depth=0)
        # Pages fetched after the last checkpoint: their queued links were lost; replay them.
        for record in sorted(self.records.values(), key=lambda r: r.record_id):
            if (
                record.record_id > last_checkpointed
                and record.outcome is FetchOutcome.FETCHED
                and record.media_type == "text/html"
                and record.category != ROBOTS_CATEGORY
                and record.sha256 is not None
                and record.canonical_url is not None
            ):
                parent = FrontierItem(
                    0,
                    record.depth,
                    0,
                    record.canonical_url,
                    record.discovered_url,
                    record.discovered_from,
                    record.category,
                )
                self._discover(self.store.read(record.sha256), record.final_url or "", parent)

    def _remember(self, record: FetchRecord) -> None:
        self.records[record_key(record)] = record
        self.next_id = max(self.next_id, record.record_id + 1)
        if record.attempts:
            self.fetch_calls += 1
            if record.category != ROBOTS_CATEGORY:
                self.category_requests[record.category] += 1
        if record.outcome is FetchOutcome.FETCHED and record.final_url != record.canonical_url:
            self.redirect_targets.add(record.final_url or "")
        if record.outcome is FetchOutcome.FETCHED and record.category != ROBOTS_CATEGORY:
            self.documents += 1
            self.category_docs[record.category] += 1

    # --- budgets ------------------------------------------------------------

    def _budget_stop(self) -> str | None:
        p = self.policy
        run_elapsed = self.clock() - self.started
        if run_elapsed >= p.max_run_duration_s:
            return "max_run_duration"
        if self.prior_elapsed + run_elapsed >= p.max_total_duration_s:
            return "max_total_duration"
        if self.fetch_calls >= p.max_fetches:
            return "max_fetches"
        if self.documents >= p.max_documents:
            return "max_documents"
        if self._downloaded() >= p.max_total_bytes:
            return "max_total_bytes"
        return None

    def _rank(self, item: FrontierItem) -> tuple[int, float, int, int, int]:
        """Frontier order; the lowest tuple is fetched next."""
        if item.is_seed:
            return (0, 0.0, 0, 0, item.seq)
        cap = self._category_cap(item.category)
        if item.url in self.redirect_targets or (
            cap is not None and self.category_docs[item.category] >= cap
        ):
            return (1, 0.0, 0, 0, item.seq)  # recorded as skipped, no request
        share = self.category_requests[item.category] / category_weight(item.category, self.policy)
        return (2, share, item.priority, item.depth, item.seq)

    def _category_cap(self, category: str) -> int | None:
        for rule in self.policy.categories:
            if rule.name == category:
                return rule.max_documents
        return None

    # --- discovery ------------------------------------------------------------

    def _admit(self, raw_url: str, discovered_from: str | None, depth: int) -> None:
        """Record or queue one discovered URL exactly once."""
        try:
            canonical = canonicalize(raw_url)
        except InvalidUrlError:
            key = f"raw:{raw_url}"
            if key not in self.frontier.seen:
                self.frontier.seen.add(key)
                self._append(
                    self._bare(
                        raw_url, None, discovered_from, depth, FetchOutcome.EXCLUDED, "invalid_url"
                    )
                )
            return
        canonical = upgrade_scheme(canonical, self.policy)
        if canonical in self.frontier.seen:
            return
        self.frontier.seen.add(canonical)
        host_class = classify_host(canonical, self.policy)
        reason: str | None = None
        outcome = FetchOutcome.EXCLUDED
        if host_class is HostClass.EXTERNAL:
            reason = "external_host"
        elif host_class is HostClass.INSTITUTIONAL:
            reason = "host_not_allowed"
        else:
            reason = exclusion_reason(canonical)
            if reason is None and depth > self.policy.max_depth:
                outcome, reason = FetchOutcome.SKIPPED, "depth_limit"
        if reason is not None:
            self._append(self._bare(raw_url, canonical, discovered_from, depth, outcome, reason))
            return
        category, priority = classify_category(canonical, self.policy)
        self.frontier.push(priority, depth, canonical, raw_url, discovered_from, category)

    def _discover(self, html: bytes, page_url: str, parent: FrontierItem) -> None:
        for link in extract_links(html, page_url):
            self._admit(link, discovered_from=parent.url, depth=parent.depth + 1)

    # --- fetching -------------------------------------------------------------

    def _process(self, item: FrontierItem) -> None:
        cap = self._category_cap(item.category)
        if item.url in self.redirect_targets:
            self._append(
                self._record(item, outcome=FetchOutcome.SKIPPED, reason="fetched_via_redirect")
            )
        elif cap is not None and self.category_docs[item.category] >= cap:
            self._append(self._record(item, outcome=FetchOutcome.SKIPPED, reason="category_cap"))
        else:
            self._fetch_item(item)

    def _fetch_item(self, item: FrontierItem) -> None:
        result = self.fetcher.fetch(item.url, self.robots)
        self.fetch_calls += 1
        self.category_requests[item.category] += 1
        record = self._record_from_result(item, result)
        self._append(record)
        if result.final_url and result.final_url != item.url:
            self.frontier.seen.add(result.final_url)
        if record.outcome is FetchOutcome.FETCHED:
            if result.final_url and result.final_url != item.url:
                self.redirect_targets.add(result.final_url)
            self.documents += 1
            self.category_docs[item.category] += 1
            if record.media_type == "text/html" and result.body is not None:
                self._discover(result.body, result.final_url or item.url, item)

    def _fetch_robots(self, url: str) -> RobotsResponse:
        previous = self.records.get(url)
        if previous is not None:  # resumed run: reuse the recorded robots.txt
            if previous.outcome is FetchOutcome.FETCHED and previous.sha256 is not None:
                return RobotsResponse(previous.http_status, self.store.read(previous.sha256))
            return RobotsResponse(
                previous.http_status
                if previous.reason and previous.reason.startswith("http_4")
                else None,
                b"",
            )
        result = self.fetcher.fetch(url, robots=None, robots_txt=True)
        self.fetch_calls += 1
        self.frontier.seen.add(url)
        item = FrontierItem(0, 0, 0, url, url, None, ROBOTS_CATEGORY)
        self._append(self._record_from_result(item, result))
        if result.outcome is FetchOutcome.FETCHED and result.body is not None:
            return RobotsResponse(result.http_status, result.body)
        status = (
            result.http_status if result.reason and result.reason.startswith("http_4") else None
        )
        return RobotsResponse(status, b"")

    # --- records --------------------------------------------------------------

    def _record_from_result(self, item: FrontierItem, result: FetchResult) -> FetchRecord:
        sha256 = None
        if result.outcome is FetchOutcome.FETCHED and result.body is not None:
            sha256 = self.store.put(result.body)
        return self._record(
            item,
            outcome=result.outcome,
            reason=result.reason,
            requested_url=result.requested_url,
            final_url=result.final_url,
            redirect_chain=result.redirect_chain,
            fetched_at=result.fetched_at,
            http_status=result.http_status,
            media_type=result.media_type,
            content_length=len(result.body) if result.body is not None else None,
            sha256=sha256,
            etag=result.etag,
            last_modified=result.last_modified,
            attempts=result.attempts,
        )

    def _record(self, item: FrontierItem, **fields: object) -> FetchRecord:
        return FetchRecord.model_validate(
            {
                "record_id": self.next_id,
                "run_id": self.run_id,
                "discovered_url": item.discovered_url,
                "discovered_from": item.discovered_from,
                "depth": item.depth,
                "category": item.category,
                "canonical_url": item.url,
                **fields,
            }
        )

    def _bare(
        self,
        raw_url: str,
        canonical: str | None,
        discovered_from: str | None,
        depth: int,
        outcome: FetchOutcome,
        reason: str,
    ) -> FetchRecord:
        category = (
            classify_category(canonical, self.policy)[0]
            if canonical
            else self.policy.default_category
        )
        item = FrontierItem(0, depth, 0, canonical or "", raw_url, discovered_from, category)
        record = self._record(item, outcome=outcome, reason=reason)
        return record if canonical else record.model_copy(update={"canonical_url": None})

    def _append(self, record: FetchRecord) -> None:
        self.writer.append(record)
        self.records[record_key(record)] = record
        self.next_id += 1
