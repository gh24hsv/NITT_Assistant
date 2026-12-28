"""Freeze a verified crawl run as an immutable corpus.

The frozen corpus is a directory of metadata only; raw bytes stay in the shared object
store and are referenced by sha256 (no duplication). Finalization refuses to run unless:

- the run's last invocation ended normally and every invocation ran clean, identical code;
- the manifest verifies (schema, contiguous ids, one record per URL, every object present
  and matching its hash) and still matches the checksum written when the run stopped;
- nothing in the remaining frontier was also recorded (manifest/checkpoint consistency);
- the target directory does not exist or is empty.

Failed, excluded, robots and skipped records are kept: the manifest is copied whole.
Files are written to a staging directory, checksummed, made read-only and renamed into
place in one step.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from contracts.crawl import CrawlRunInfo, FetchOutcome
from ingest.crawl.coverage import build_report, render_markdown
from ingest.crawl.crawler import ROBOTS_CATEGORY, RunPaths, record_key
from ingest.crawl.frontier import load_checkpoint
from ingest.crawl.manifest import read_manifest, verify_manifest
from ingest.crawl.rawstore import RawStore

CORPUS_NAME = re.compile(r"^corpus-[a-z0-9][a-z0-9-]*$")
CHECKSUMS = "SHA256SUMS"


class FinalizeError(Exception):
    """The run cannot be frozen; nothing was written."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_run(paths: RunPaths, store: RawStore) -> CrawlRunInfo:
    info = CrawlRunInfo.model_validate_json(paths.run_info.read_text("utf-8"))
    if info.finished_at is None or not info.invocations:
        raise FinalizeError("the run's last invocation did not finish; resume it first")
    versions = {i.code_version for i in info.invocations}
    if any(i.code_dirty for i in info.invocations) or len(versions) != 1 or "unknown" in versions:
        raise FinalizeError(f"run used uncommitted or mixed crawler code: {sorted(versions)}")
    report = verify_manifest(paths.manifest, store)
    if not report.ok:
        raise FinalizeError("manifest verification failed: " + "; ".join(report.problems[:5]))
    recorded = paths.run_dir / "MANIFEST.sha256"
    if recorded.exists() and recorded.read_text("utf-8").split()[0] != _sha256_file(paths.manifest):
        raise FinalizeError("manifest.jsonl changed after the run stopped")
    if paths.checkpoint.exists():
        keys = {record_key(r) for r in read_manifest(paths.manifest)}
        queued = load_checkpoint(paths.checkpoint).frontier.items()
        overlap = [i.url for i in queued if i.url in keys]
        if overlap:
            raise FinalizeError(f"{len(overlap)} frontier URLs are also recorded")
    return info


def finalize(run_dir: Path, corpus_dir: Path, store: RawStore) -> dict[str, Any]:
    if not CORPUS_NAME.match(corpus_dir.name):
        raise FinalizeError(f"corpus name must match {CORPUS_NAME.pattern}")
    if corpus_dir.exists() and any(corpus_dir.iterdir()):
        raise FinalizeError(f"{corpus_dir} already exists and is not empty; refusing to overwrite")
    paths = RunPaths(run_dir)
    info = _check_run(paths, store)
    records = read_manifest(paths.manifest)
    docs = [
        r for r in records if r.outcome is FetchOutcome.FETCHED and r.category != ROBOTS_CATEGORY
    ]
    coverage = build_report(paths)

    staging = corpus_dir.parent / f".{corpus_dir.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        shutil.copyfile(paths.manifest, staging / "manifest.jsonl")
        shutil.copyfile(paths.run_info, staging / "run.json")
        if paths.checkpoint.exists():
            shutil.copyfile(paths.checkpoint, staging / "frontier_at_stop.json")
        (staging / "coverage.json").write_text(json.dumps(coverage, indent=2), "utf-8")
        (staging / "coverage.md").write_text(render_markdown(coverage), "utf-8")
        corpus = {
            "corpus": corpus_dir.name,
            "run_id": info.run_id,
            "finalized_at": datetime.now(UTC).isoformat(),
            "code_version": info.code_version,
            "policy_sha256": info.policy_sha256,
            "manifest_sha256": _sha256_file(paths.manifest),
            "objects": "objects/sha256 under NITT_DATA_DIR (content-addressed, not copied)",
            "stop_reason": info.stop_reason,
            "elapsed_s": round(info.elapsed_s, 1),
            "downloaded_bytes": info.downloaded_bytes,
            "records": len(records),
            "outcomes": dict(Counter(r.outcome.value for r in records)),
            "documents": len(docs),
            "unique_objects": len({r.sha256 for r in docs}),
            "by_media_type": dict(Counter(r.media_type for r in docs)),
        }
        (staging / "CORPUS.json").write_text(json.dumps(corpus, indent=2), "utf-8")
        files = sorted(p.name for p in staging.iterdir())
        sums = "".join(f"{_sha256_file(staging / name)}  {name}\n" for name in files)
        (staging / CHECKSUMS).write_text(sums, "utf-8")
        for path in staging.iterdir():
            path.chmod(0o444)
        if corpus_dir.exists():
            corpus_dir.rmdir()  # empty (checked above)
        os.rename(staging, corpus_dir)
        corpus_dir.chmod(0o555)
    except BaseException:
        if staging.exists():
            for path in staging.iterdir():
                path.chmod(0o644)
            shutil.rmtree(staging)
        raise
    return corpus


def verify_corpus(corpus_dir: Path, store: RawStore) -> list[str]:
    """Problems with a frozen corpus (empty list = verified)."""
    problems: list[str] = []
    sums = corpus_dir / CHECKSUMS
    if not sums.exists():
        return [f"{CHECKSUMS} missing"]
    for line in sums.read_text("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = corpus_dir / name
        if not path.exists() or _sha256_file(path) != digest:
            problems.append(f"{name} does not match {CHECKSUMS}")
    corpus = json.loads((corpus_dir / "CORPUS.json").read_text("utf-8"))
    if _sha256_file(corpus_dir / "manifest.jsonl") != corpus["manifest_sha256"]:
        problems.append("manifest.jsonl does not match CORPUS.json")
    problems += verify_manifest(corpus_dir / "manifest.jsonl", store).problems
    return problems
