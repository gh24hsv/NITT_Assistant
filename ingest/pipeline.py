"""Resumable ingest stages over a document selection.

``load -> parse -> chunk -> embed -> snapshot``. Each stage reads what earlier stages
persisted, skips (``reused``) work whose output already exists for the configured identity,
and writes each document's output in its own transaction, so a stage can be interrupted
and re-run at any point without duplicates. Stages are run as separate processes (see
``ingest.__main__``) so that the parser and the embedding model are never loaded together.
"""

from __future__ import annotations

import resource
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psycopg

from config.ingest import IngestSettings
from ingest.chunk import (
    ChunkStats,
    TokenCounter,
    build_chunks,
    ensure_chunking_config,
    insert_chunks,
    load_blocks,
)
from ingest.crawl.rawstore import CorruptObjectError, RawStore
from ingest.embed import (
    DocumentEncoder,
    copy_identical_vectors,
    ensure_embedding_config,
    insert_vectors,
    missing_chunks,
)
from ingest.events import Outcome, record_event
from ingest.load import SelectedRecord
from ingest.parser_base import ParseFailedError, Parser
from ingest.publish import (
    ValidationReport,
    publish,
    set_members,
    set_representation,
    staging_snapshot,
    validate,
)
from ingest.store import find_parse_revision, insert_parse_revision


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)  # macOS: bytes


@dataclass
class StageReport:
    stage: str
    outcomes: Counter[str] = field(default_factory=Counter)
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocVersion:
    doc_version_id: int
    raw_sha256: str
    media_type: str
    canonical_url: str


def selection_doc_versions(
    conn: psycopg.Connection[Any], selection: list[SelectedRecord]
) -> list[DocVersion]:
    """The document versions the selected manifest records were loaded into."""
    keys = [(s.run_id, s.record_id) for s in selection]
    rows = conn.execute(
        "SELECT DISTINCT dv.doc_version_id, dv.raw_sha256, r.media_type, s.canonical_url"
        " FROM unnest(%s::text[], %s::int[]) AS k(run_id, record_id)"
        " JOIN fetch_log f ON f.crawl_run_id = k.run_id AND f.crawl_record_id = k.record_id"
        " JOIN document_version dv ON dv.source_id = f.source_id AND dv.raw_sha256 = f.raw_sha256"
        " JOIN raw_object r ON r.sha256 = dv.raw_sha256 JOIN source s ON s.source_id = dv.source_id"
        " ORDER BY dv.doc_version_id",
        ([k[0] for k in keys], [k[1] for k in keys]),
    ).fetchall()
    return [DocVersion(int(r[0]), r[1], r[2], r[3]) for r in rows]


# -- parse ----------------------------------------------------------------------------


def parse_stage(
    conn: psycopg.Connection[Any],
    docs: list[DocVersion],
    parser_factory: Callable[[], Parser],
    store: RawStore,
    run_label: str,
    log: Callable[[str], None] = print,
) -> StageReport:
    report = StageReport("parse")
    started = time.perf_counter()
    parser: Parser | None = None
    for i, doc in enumerate(docs, 1):
        if parser is None:
            parser = parser_factory()
        existing = find_parse_revision(
            conn, doc.doc_version_id, parser.name, parser.version, parser.config_hash
        )
        if existing is not None:
            with conn.transaction():
                record_event(
                    conn,
                    run_label,
                    "parse",
                    "reused",
                    raw_sha256=doc.raw_sha256,
                    doc_version_id=doc.doc_version_id,
                    parse_revision_id=existing[0],
                    config_hash=parser.config_hash,
                    detail={"quality": existing[1]},
                )
            report.outcomes["reused"] += 1
            continue
        t = time.perf_counter()
        error: str | None
        try:
            parsed = parser.parse(store.read(doc.raw_sha256), doc.media_type)
        except (ParseFailedError, CorruptObjectError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # recorded with its traceback, never swallowed silently
            error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
        else:
            error = None
        seconds = round(time.perf_counter() - t, 2)
        with conn.transaction():
            if error is not None:
                record_event(
                    conn,
                    run_label,
                    "parse",
                    "failed",
                    raw_sha256=doc.raw_sha256,
                    doc_version_id=doc.doc_version_id,
                    config_hash=parser.config_hash,
                    detail={
                        "error": error[:4000],
                        "seconds": seconds,
                        "parser_version": parser.version,
                    },
                )
                report.outcomes["failed"] += 1
                log(f"[parse {i}/{len(docs)}] FAILED {doc.raw_sha256[:10]} {error.splitlines()[0]}")
                continue
            revision = insert_parse_revision(
                conn, doc.doc_version_id, parser.name, parser.version, parser.config_hash, parsed
            )
            outcome: Outcome = "created" if parsed.quality == "ok" else "quarantined"
            record_event(
                conn,
                run_label,
                "parse",
                outcome,
                raw_sha256=doc.raw_sha256,
                doc_version_id=doc.doc_version_id,
                parse_revision_id=revision,
                config_hash=parser.config_hash,
                detail={
                    "seconds": seconds,
                    "peak_rss_mb": peak_rss_mb(),
                    "pages": parsed.diagnostics.get("pages"),
                    "blocks": len(parsed.blocks),
                    "reasons": list(parsed.quality_reasons),
                },
            )
        report.outcomes[outcome] += 1
        log(
            f"[parse {i}/{len(docs)}] {outcome} {doc.raw_sha256[:10]} {doc.media_type}"
            f" pages={parsed.diagnostics.get('pages')} blocks={len(parsed.blocks)} {seconds}s"
            f" rss={peak_rss_mb()}MB {list(parsed.quality_reasons) or ''}"
        )
    report.seconds = round(time.perf_counter() - started, 1)
    report.peak_rss_mb = peak_rss_mb()
    return report


def current_revisions(
    conn: psycopg.Connection[Any],
    docs: list[DocVersion],
    parser_name: str,
    parser_version: str,
    config_hash: str,
) -> dict[int, tuple[int, str]]:
    """doc_version_id -> (parse_revision_id, quality) for the configured parser identity."""
    out = {}
    for doc in docs:
        found = find_parse_revision(
            conn, doc.doc_version_id, parser_name, parser_version, config_hash
        )
        if found is not None:
            out[doc.doc_version_id] = found
    return out


# -- chunk ----------------------------------------------------------------------------


def chunk_stage(
    conn: psycopg.Connection[Any],
    revisions: dict[int, tuple[int, str]],
    titles: dict[int, str],
    settings: IngestSettings,
    run_label: str,
    count_tokens: TokenCounter | None = None,
) -> tuple[StageReport, int]:
    report = StageReport("chunk")
    started = time.perf_counter()
    with conn.transaction():
        config_id = ensure_chunking_config(conn, settings.chunk)
    totals = ChunkStats()
    for doc_version_id, (revision, quality) in sorted(revisions.items()):
        if quality != "ok":
            continue  # quarantined revisions are not indexed
        exists = conn.execute(
            "SELECT count(*) FROM chunk WHERE parse_revision_id = %s AND chunking_config_id = %s",
            (revision, config_id),
        ).fetchone()
        with conn.transaction():
            if exists and exists[0]:
                record_event(
                    conn,
                    run_label,
                    "chunk",
                    "reused",
                    doc_version_id=doc_version_id,
                    parse_revision_id=revision,
                    detail={"chunks": exists[0], "chunking_config_id": config_id},
                )
                report.outcomes["reused"] += 1
                continue
            blocks, deps = load_blocks(conn, revision)
            stats = ChunkStats()
            drafts = build_chunks(
                blocks, deps, titles.get(doc_version_id, ""), settings.chunk, stats, count_tokens
            )
            if not drafts:
                record_event(
                    conn,
                    run_label,
                    "chunk",
                    "failed",
                    doc_version_id=doc_version_id,
                    parse_revision_id=revision,
                    detail={"error": "no chunkable text"},
                )
                report.outcomes["failed"] += 1
                continue
            insert_chunks(conn, revision, config_id, drafts)
            record_event(
                conn,
                run_label,
                "chunk",
                "created",
                doc_version_id=doc_version_id,
                parse_revision_id=revision,
                detail={
                    "chunks": len(drafts),
                    "chunking_config_id": config_id,
                    "split_tables": stats.split_tables,
                    "split_units": stats.split_units,
                    "table_fragments": stats.table_fragments,
                    "column_split_tables": stats.column_split_tables,
                    "over_token_limit": stats.over_token_limit,
                },
            )
        report.outcomes["created"] += 1
        totals.chunks += stats.chunks
        totals.split_tables += stats.split_tables
        totals.split_units += stats.split_units
        totals.table_fragments += stats.table_fragments
        totals.column_split_tables += stats.column_split_tables
        totals.over_token_limit += stats.over_token_limit
        totals.words.extend(stats.words)
    words = sorted(totals.words)
    report.detail = {
        "chunking_config_id": config_id,
        "new_chunks": totals.chunks,
        "split_tables": totals.split_tables,
        "split_units": totals.split_units,
        "table_fragments": totals.table_fragments,
        "column_split_tables": totals.column_split_tables,
        "over_token_limit": totals.over_token_limit,
        "words_median": words[len(words) // 2] if words else 0,
        "words_max": words[-1] if words else 0,
    }
    report.seconds = round(time.perf_counter() - started, 1)
    report.peak_rss_mb = peak_rss_mb()
    return report, config_id


# -- embed ----------------------------------------------------------------------------


def embed_stage(
    conn: psycopg.Connection[Any],
    revisions: dict[int, tuple[int, str]],
    chunking_config_id: int,
    encoder: DocumentEncoder,
    run_label: str,
    runtime: dict[str, Any],
    log: Callable[[str], None] = print,
) -> tuple[StageReport, int]:
    report = StageReport("embed")
    started = time.perf_counter()
    with conn.transaction():
        config_id = ensure_embedding_config(conn, encoder.spec)
    n_chunks = n_words = n_copied = 0
    ok = [(d, r) for d, (r, q) in sorted(revisions.items()) if q == "ok"]
    for i, (doc_version_id, revision) in enumerate(ok, 1):
        with conn.transaction():
            copied = copy_identical_vectors(conn, revision, chunking_config_id, config_id)
        n_copied += copied
        todo = missing_chunks(conn, revision, chunking_config_id, config_id)
        if not todo:
            with conn.transaction():
                record_event(
                    conn,
                    run_label,
                    "embed",
                    "reused",
                    doc_version_id=doc_version_id,
                    parse_revision_id=revision,
                    config_hash=encoder.config_hash,
                    detail={"copied_vectors": copied},
                )
            report.outcomes["reused"] += 1
            continue
        t = time.perf_counter()
        vectors = encoder.embed_documents([h for _, h, _ in todo], [b for _, _, b in todo])
        with conn.transaction():
            insert_vectors(conn, config_id, [c for c, _, _ in todo], vectors)
            record_event(
                conn,
                run_label,
                "embed",
                "created",
                doc_version_id=doc_version_id,
                parse_revision_id=revision,
                config_hash=encoder.config_hash,
                detail={
                    "chunks": len(todo),
                    "copied_vectors": copied,
                    "seconds": round(time.perf_counter() - t, 2),
                    **runtime,
                },
            )
        report.outcomes["created"] += 1
        n_chunks += len(todo)
        n_words += sum(len(f"{h} {b}".split()) for _, h, b in todo)
        log(
            f"[embed {i}/{len(ok)}] {len(todo)} chunks in {time.perf_counter() - t:.1f}s"
            f" rss={peak_rss_mb()}MB"
        )
    report.seconds = round(time.perf_counter() - started, 1)
    report.peak_rss_mb = peak_rss_mb()
    report.detail = {
        "embedding_config_id": config_id,
        "new_vectors": n_chunks,
        "copied_vectors": n_copied,
        "words": n_words,
        **runtime,
    }
    return report, config_id


# -- snapshot -------------------------------------------------------------------------


def snapshot_stage(
    conn: psycopg.Connection[Any],
    label: str,
    revisions: dict[int, tuple[int, str]],
    chunking_config_id: int,
    embedding_config_id: int,
    settings: IngestSettings,
    run_label: str,
    do_publish: bool,
) -> ValidationReport:
    snapshot_id = staging_snapshot(conn, label)
    set_representation(conn, snapshot_id, chunking_config_id, embedding_config_id)
    members = {d: r for d, (r, q) in revisions.items() if q == "ok"}
    quarantined = sum(1 for _, q in revisions.values() if q != "ok")
    set_members(conn, snapshot_id, members)
    report = validate(
        conn, snapshot_id, quarantined, settings.max_coverage_drop, settings.max_quarantine_fraction
    )
    with conn.transaction():
        record_event(
            conn,
            run_label,
            "snapshot",
            "created" if report.ok else "failed",
            detail={
                "snapshot_id": snapshot_id,
                "label": label,
                "members": report.members,
                "chunks": report.chunks,
                "problems": report.problems,
                "publish": do_publish,
            },
        )
    if do_publish and report.ok:
        publish(conn, report)
    return report
