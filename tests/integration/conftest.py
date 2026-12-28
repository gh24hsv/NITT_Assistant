"""Fixtures shared by the ingest and answer-path integration tests: the synthetic corpus
(raw store + manifest), a connection to a fresh migrated database, and the synthetic
snapshot with engine dependencies."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest

from config.answer import AnswerSettings
from config.ingest import IngestSettings
from contracts.crawl import FetchOutcome, FetchRecord
from contracts.ids import SnapshotId
from core.planner.engine import EngineDeps
from db.connection import connect
from ingest.crawl.manifest import ManifestWriter
from ingest.crawl.rawstore import RawStore
from tests.integration.synthetic_corpus import DOCS, RUN


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    store = RawStore(tmp_path)
    run_dir = tmp_path / "manifests" / RUN
    run_dir.mkdir(parents=True)
    writer = ManifestWriter(run_dir / "manifest.jsonl")
    for i, (url, body) in enumerate(DOCS.items(), 1):
        data = body.encode()
        digest = store.put(data)
        media = "application/pdf" if url.endswith(".pdf") else "text/html"
        writer.append(
            FetchRecord(
                record_id=i,
                run_id=RUN,
                discovered_url=url,
                discovered_from=None,
                depth=0,
                category="students",
                canonical_url=url,
                requested_url=url,
                final_url=url,
                outcome=FetchOutcome.FETCHED,
                fetched_at=datetime(2026, 12, 5, 10, i, tzinfo=UTC),
                http_status=200,
                media_type=media,
                content_length=len(data),
                sha256=digest,
            )
        )
    digest = hashlib.sha256((run_dir / "manifest.jsonl").read_bytes()).hexdigest()
    (run_dir / "MANIFEST.sha256").write_text(f"{digest}  manifest.jsonl\n")
    return tmp_path


@pytest.fixture
def conn(fresh_db: str) -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with connect(fresh_db, autocommit=True) as c:
        yield c


@pytest.fixture
def built(conn: Any, data_dir: Path) -> tuple[Any, SnapshotId, EngineDeps]:
    """The synthetic corpus ingested into a published snapshot, with engine dependencies
    (deterministic test encoder, no reranker, prose or planner)."""
    from tests.integration.test_ingest_pipeline import FakeEncoder, _build

    encoder = FakeEncoder()
    report, _ = _build(conn, data_dir, IngestSettings(max_quarantine_fraction=0.5), encoder)
    assert report.ok, report.problems
    # the bag-of-words test encoder has a different cosine scale than BGE-M3
    deps = EngineDeps(encoder=encoder, settings=AnswerSettings(min_top_dense_cosine=0.3))
    return conn, SnapshotId(report.snapshot_id), deps
