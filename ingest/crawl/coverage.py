"""Coverage report for one crawl run.

Reports what was observed, never a claim of exhaustive coverage.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any
from urllib.parse import urlsplit

from contracts.crawl import CrawlRunInfo, FetchOutcome
from ingest.crawl.canonical import canonicalize
from ingest.crawl.crawler import ROBOTS_CATEGORY, RunPaths, record_key
from ingest.crawl.frontier import load_checkpoint
from ingest.crawl.manifest import read_manifest


def _section(url: str) -> str:
    segments = [s for s in urlsplit(url).path.split("/") if s]
    if segments[:1] == ["home"]:
        segments = segments[1:]
    return "/".join(segments[:2]) or "(root)"


def build_report(paths: RunPaths) -> dict[str, Any]:
    info = CrawlRunInfo.model_validate_json(paths.run_info.read_text("utf-8"))
    records = read_manifest(paths.manifest)
    remaining = load_checkpoint(paths.checkpoint).frontier if paths.checkpoint.exists() else None
    docs = [
        r for r in records if r.outcome is FetchOutcome.FETCHED and r.category != ROBOTS_CATEGORY
    ]

    by_outcome = Counter(r.outcome.value for r in records)
    reasons: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        if r.reason:
            reasons[r.outcome.value][r.reason] += 1
    sha_counts = Counter(r.sha256 for r in docs)
    unique_sizes = {r.sha256: r.content_length or 0 for r in docs}
    sections: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        if r.canonical_url and r.reason not in ("external_host", "host_not_allowed"):
            sections[_section(r.canonical_url)][r.outcome.value] += 1
    subdomains = Counter(
        urlsplit(r.canonical_url).hostname
        for r in records
        if r.reason == "host_not_allowed" and r.canonical_url
    )
    seeds = []
    by_key = {record_key(r): r for r in records}
    for seed in info.policy.get("seeds", []):
        record = by_key.get(canonicalize(seed))
        seeds.append(
            {
                "seed": seed,
                "outcome": record.outcome.value if record else "not_reached",
                "reason": record.reason if record else None,
            }
        )
    return {
        "run_id": info.run_id,
        "started_at": info.started_at.isoformat(),
        "finished_at": info.finished_at.isoformat() if info.finished_at else None,
        "stop_reason": info.stop_reason,
        "code_version": info.code_version,
        "code_dirty": info.code_dirty,
        "policy_sha256": info.policy_sha256,
        "invocations": len(info.invocations),
        "elapsed_s": round(info.elapsed_s, 1),
        "downloaded_bytes": info.downloaded_bytes,
        "records": len(records),
        "discovered_urls": len(records) + (len(remaining) if remaining else 0),
        "not_fetched_in_frontier": len(remaining) if remaining else 0,
        "not_fetched_by_category": dict(Counter(i.category for i in remaining.items()))
        if remaining
        else {},
        "outcomes": dict(by_outcome),
        "reasons": {k: dict(v) for k, v in reasons.items()},
        "documents_fetched": len(docs),
        "unique_objects": len(sha_counts),
        "by_media_type": dict(Counter(r.media_type for r in docs)),
        "by_category": dict(Counter(r.category for r in docs)),
        "document_bytes": sum(r.content_length or 0 for r in docs),
        "unique_bytes": sum(unique_sizes.values()),
        "duplicate_content_records": sum(c for c in sha_counts.values() if c > 1),
        "duplicate_content_groups": sum(1 for c in sha_counts.values() if c > 1),
        "sections": {k: dict(v) for k, v in sorted(sections.items())},
        "excluded_subdomains": dict(subdomains.most_common()),
        "robots_disallowed": by_outcome.get(FetchOutcome.ROBOTS_DISALLOWED.value, 0),
        "seeds": seeds,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Crawl coverage: {report['run_id']}",
        "",
        f"Observed coverage only; not a claim that the site was crawled exhaustively. "
        f"Stop reason: **{report['stop_reason']}**. Code: `{report['code_version']}`"
        f"{' (dirty)' if report['code_dirty'] else ''}.",
        "",
        "| Measure | Value |",
        "| --- | --- |",
    ]
    for key in (
        "elapsed_s",
        "invocations",
        "discovered_urls",
        "records",
        "documents_fetched",
        "unique_objects",
        "downloaded_bytes",
        "document_bytes",
        "unique_bytes",
        "duplicate_content_records",
        "duplicate_content_groups",
        "robots_disallowed",
        "not_fetched_in_frontier",
    ):
        lines.append(f"| {key} | {report[key]} |")
    for title, key in (
        ("Outcomes", "outcomes"),
        ("Documents by media type", "by_media_type"),
        ("Documents by category", "by_category"),
        ("Not fetched (frontier) by category", "not_fetched_by_category"),
        ("Discovered institutional subdomains (not crawled)", "excluded_subdomains"),
    ):
        lines += ["", f"## {title}", ""]
        lines += [f"- {k}: {v}" for k, v in report[key].items()] or ["- none"]
    lines += ["", "## Reasons by outcome", ""]
    for outcome, counts in report["reasons"].items():
        lines.append(f"- **{outcome}**: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    lines += ["", "## Seeds", ""]
    lines += [
        f"- {s['seed']}: {s['outcome']}" + (f" ({s['reason']})" if s["reason"] else "")
        for s in report["seeds"]
    ]
    lines += ["", "## Sections", "", "| Section | Outcomes |", "| --- | --- |"]
    lines += [f"| {k} | {json.dumps(v)} |" for k, v in report["sections"].items()]
    return "\n".join(lines) + "\n"


def write_report(paths: RunPaths) -> dict[str, Any]:
    report = build_report(paths)
    (paths.run_dir / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (paths.run_dir / "coverage.md").write_text(render_markdown(report), encoding="utf-8")
    return report
