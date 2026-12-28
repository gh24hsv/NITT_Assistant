"""Load selected crawl records into the immutable evidence layer.

For each selected manifest record: verify the manifest against the checksum written when
its run stopped, verify the raw object's bytes against its sha256, then insert (idempotently)
``raw_object``, ``source``, ``fetch_log`` and ``document_version``. Distinct sources and
fetches are never merged because their bytes match: identity is (canonical URL) for a
source, (run, record id) for a fetch, and (source, sha256) for a document version.

Every selected record ends with an ``ingest_event`` (created, reused or failed).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psycopg

from contracts.crawl import FetchOutcome, FetchRecord
from ingest.crawl.manifest import read_manifest
from ingest.crawl.rawstore import CorruptObjectError, RawStore
from ingest.events import Outcome, record_event


class LoadError(Exception):
    """A manifest cannot be trusted (checksum mismatch); nothing from it is loaded."""


@dataclass(frozen=True)
class SelectedRecord:
    run_id: str
    record_id: int
    raw_sha256: str


@dataclass(frozen=True)
class LoadedDocument:
    selected: SelectedRecord
    doc_version_id: int | None  # None when loading failed
    outcome: str  # created | reused | failed
    detail: str = ""


def read_selection(path: Path) -> list[SelectedRecord]:
    """Read a document selection (e.g. eval/devsets/a6-dev-*.json)."""
    payload = json.loads(path.read_text("utf-8"))
    return [
        SelectedRecord(d["source_run"], int(d["source_record_id"]), d["raw_sha256"])
        for d in payload["documents"]
    ]


def manifest_path(data_dir: Path, run_id: str) -> Path:
    """The manifest of a crawl run (``manifests/<run>``) or a frozen corpus (``<corpus>``)."""
    for candidate in (data_dir / "manifests" / run_id, data_dir / run_id):
        if (candidate / "manifest.jsonl").is_file():
            return candidate / "manifest.jsonl"
    raise LoadError(f"no manifest for run {run_id!r} under the data directory")


def _verified_manifest(path: Path) -> dict[int, FetchRecord]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    recorded = path.parent / "MANIFEST.sha256"
    sums = path.parent / "SHA256SUMS"
    if recorded.is_file():
        expected = recorded.read_text("utf-8").split()[0]
    elif sums.is_file():
        lines = [ln.split("  ", 1) for ln in sums.read_text("utf-8").splitlines()]
        expected = next((d for d, name in lines if name == "manifest.jsonl"), "")
    else:
        raise LoadError(f"{path.parent.name}: no recorded manifest checksum")
    if digest != expected:
        raise LoadError(f"{path.parent.name}: manifest.jsonl does not match its checksum")
    return {r.record_id: r for r in read_manifest(path)}


def _upsert_document(
    conn: psycopg.Connection[Any],
    rec: FetchRecord,
    data_dir: Path,
    store: RawStore,
    max_interval_days: int,
) -> tuple[int, bool]:
    """Insert the record's rows; returns (doc_version_id, created)."""
    assert rec.sha256 is not None
    assert rec.canonical_url is not None
    assert rec.fetched_at is not None
    storage_uri = store.path_for(rec.sha256).relative_to(data_dir).as_posix()
    conn.execute(
        "INSERT INTO raw_object (sha256, byte_size, media_type, storage_uri)"
        " VALUES (%s, %s, %s, %s) ON CONFLICT (sha256) DO NOTHING",
        (rec.sha256, rec.content_length, rec.media_type, storage_uri),
    )
    conn.execute(
        "INSERT INTO source (canonical_url, host, source_class, etag, last_modified, max_interval)"
        " VALUES (%s, %s, %s, %s, %s, make_interval(days => %s))"
        " ON CONFLICT (canonical_url) DO NOTHING",
        (
            rec.canonical_url,
            urlsplit(rec.canonical_url).hostname or "",
            rec.category,
            rec.etag,
            rec.last_modified,
            max_interval_days,
        ),
    )
    source_id = conn.execute(
        "SELECT source_id FROM source WHERE canonical_url = %s", (rec.canonical_url,)
    ).fetchone()
    assert source_id is not None
    conn.execute(
        "INSERT INTO fetch_log (source_id, fetched_at, http_status, raw_sha256, final_url,"
        " crawl_run_id, crawl_record_id) VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (crawl_run_id, crawl_record_id) DO NOTHING",
        (
            source_id[0],
            rec.fetched_at,
            rec.http_status,
            rec.sha256,
            rec.final_url,
            rec.run_id,
            rec.record_id,
        ),
    )
    fetch = conn.execute(
        "SELECT fetch_id, fetched_at, source_id, raw_sha256 FROM fetch_log"
        " WHERE crawl_run_id = %s AND crawl_record_id = %s",
        (rec.run_id, rec.record_id),
    ).fetchone()
    assert fetch is not None
    if (fetch[2], fetch[3]) != (source_id[0], rec.sha256):
        raise LoadError(f"{rec.run_id}#{rec.record_id} was loaded earlier with other identity")
    row = conn.execute(
        "INSERT INTO document_version (source_id, raw_sha256, first_fetch_id, first_observed_at)"
        " VALUES (%s, %s, %s, %s) ON CONFLICT (source_id, raw_sha256) DO NOTHING"
        " RETURNING doc_version_id",
        (source_id[0], rec.sha256, fetch[0], fetch[1]),
    ).fetchone()
    if row is not None:
        return int(row[0]), True
    existing = conn.execute(
        "SELECT doc_version_id FROM document_version WHERE source_id = %s AND raw_sha256 = %s",
        (source_id[0], rec.sha256),
    ).fetchone()
    assert existing is not None
    return int(existing[0]), False


def load_selection(
    conn: psycopg.Connection[Any],
    selection: list[SelectedRecord],
    data_dir: Path,
    run_label: str,
    max_interval_days: int = 30,
) -> list[LoadedDocument]:
    """Load every selected record; one transaction per record, one event per record."""
    store = RawStore(data_dir)
    manifests: dict[str, dict[int, FetchRecord]] = {}
    results: list[LoadedDocument] = []
    for sel in sorted(selection, key=lambda s: (s.run_id, s.record_id)):
        if sel.run_id not in manifests:
            manifests[sel.run_id] = _verified_manifest(manifest_path(data_dir, sel.run_id))
        rec = manifests[sel.run_id].get(sel.record_id)
        problem = None
        if rec is None:
            problem = "record not in manifest"
        elif rec.outcome is not FetchOutcome.FETCHED:
            problem = f"record outcome is {rec.outcome.value}"
        elif rec.sha256 != sel.raw_sha256:
            problem = "selection sha256 differs from the manifest record"
        else:
            try:
                store.verify(sel.raw_sha256)
            except CorruptObjectError as exc:
                problem = str(exc)
        with conn.transaction():
            if problem is not None or rec is None:
                record_event(
                    conn,
                    run_label,
                    "load",
                    "failed",
                    raw_sha256=sel.raw_sha256,
                    detail={"run": sel.run_id, "record": sel.record_id, "error": problem},
                )
                results.append(LoadedDocument(sel, None, "failed", problem or ""))
                continue
            doc_version_id, created = _upsert_document(
                conn, rec, data_dir, store, max_interval_days
            )
            outcome: Outcome = "created" if created else "reused"
            record_event(
                conn,
                run_label,
                "load",
                outcome,
                raw_sha256=sel.raw_sha256,
                doc_version_id=doc_version_id,
                detail={"run": sel.run_id, "record": sel.record_id},
            )
            results.append(LoadedDocument(sel, doc_version_id, outcome))
    return results
