"""Ingest path end to end on synthetic data (I1, I2, I5, I11).

Real PostgreSQL in a private database (stages commit per document). The parser and the
encoder are deterministic test doubles implementing the ``Parser`` and encoder protocols,
so the tests exercise orchestration, persistence, resumability, reuse and retrieval
without loading models (the real parser is covered by test_docling_parser.py).
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import psycopg
import pytest

from config.ingest import ChunkSettings, IngestSettings, ParseSettings
from contracts.crawl import FetchRecord
from contracts.evidence import AnswerState, OperatorStatus
from contracts.ids import SnapshotId
from contracts.parse import BlockDependency, BlockType, ParsedBlock, ParsedDocument
from contracts.representation import EmbeddingSpec
from core.operators.search_text import SearchParams, search_text
from ingest.crawl.rawstore import RawStore
from ingest.load import LoadError, SelectedRecord, load_selection
from ingest.parser_base import ParseFailedError
from ingest.pipeline import (
    chunk_stage,
    current_revisions,
    embed_stage,
    parse_stage,
    selection_doc_versions,
    snapshot_stage,
)
from tests.integration.synthetic_corpus import RUN

pytestmark = pytest.mark.db


class FakeParser:
    """Line format: '# h' heading, '1. x' enumerated step, 'However ...' condition."""

    name = "fake"

    def __init__(self, config: str = "c1", interrupt_on: str | None = None) -> None:
        self.version = "fake-1"
        self.config_hash = hashlib.sha256(config.encode()).hexdigest()
        self.interrupt_on = interrupt_on
        self.calls = 0

    def parse(self, data: bytes, media_type: str) -> ParsedDocument:
        self.calls += 1
        text = data.decode()
        if self.interrupt_on and self.interrupt_on in text:
            raise KeyboardInterrupt
        if text.startswith("FAIL"):
            raise ParseFailedError("synthetic unreadable document")
        blocks: list[ParsedBlock] = []
        deps: list[BlockDependency] = []
        heading: int | None = None
        first_step: int | None = None
        for line in text.splitlines():
            i = len(blocks)
            if line.startswith("# "):
                blocks.append(
                    ParsedBlock(ord=i, type=BlockType.HEADING, level=1, text=line[2:], page=1)
                )
                heading, first_step = i, None
            elif re.match(r"\d+\. ", line):
                marker, body = line.split(" ", 1)
                blocks.append(
                    ParsedBlock(
                        ord=i,
                        type=BlockType.LIST_ITEM,
                        text=body,
                        page=1,
                        parent_ord=heading,
                        attrs={"enumerated": True, "marker": marker},
                    )
                )
                if first_step is None:
                    first_step = i
                else:
                    deps.append(
                        BlockDependency(block_ord=i, depends_on_ord=first_step, kind="step_list")
                    )
            else:
                blocks.append(
                    ParsedBlock(
                        ord=i, type=BlockType.PARAGRAPH, text=line, page=1, parent_ord=heading
                    )
                )
                if line.startswith("However"):
                    deps.append(
                        BlockDependency(
                            block_ord=i, depends_on_ord=i - 1, kind="condition_exception"
                        )
                    )
        quarantined = text.startswith("QUARANTINE")
        return ParsedDocument(
            media_type=media_type,
            title="Synthetic " + (blocks[0].text if blocks else ""),
            blocks=tuple(blocks),
            dependencies=tuple(deps),
            quality="quarantined" if quarantined else "ok",
            quality_reasons=("low_text_yield",) if quarantined else (),
            diagnostics={"pages": 1},
        )


VOCAB = ["hostel", "warden", "form", "mess", "breakfast", "library", "books", "students"]


class FakeEncoder:
    """Bag-of-words over a tiny vocabulary: similar text gives similar vectors."""

    def __init__(self, revision: str = "1", fail_after: int | None = None) -> None:
        self.spec = EmbeddingSpec(
            model_id="test-bow",
            model_revision=revision,
            dims=len(VOCAB),
            normalized=True,
            max_input_tokens=64,
            input_template="{header}\n\n{body}",
        )
        self.config_hash = self.spec.config_hash()
        self.fail_after = fail_after
        self.batches = 0

    def _vec(self, text: str) -> list[float]:
        words = re.findall(r"[a-z]+", text.lower())
        v = [float(sum(w.startswith(t) for w in words)) + 0.01 for t in VOCAB]
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    def embed_documents(self, headers: list[str], bodies: list[str]) -> list[list[float]]:
        self.batches += 1
        if self.fail_after is not None and self.batches > self.fail_after:
            raise KeyboardInterrupt
        return [self._vec(f"{h} {b}") for h, b in zip(headers, bodies, strict=True)]

    def encode_query(self, query: str) -> list[float]:
        return self._vec(query)


def _selection(data_dir: Path) -> list[SelectedRecord]:
    lines = (data_dir / "manifests" / RUN / "manifest.jsonl").read_text().splitlines()
    records = [FetchRecord.model_validate_json(ln) for ln in lines]
    return [SelectedRecord(RUN, r.record_id, r.sha256 or "") for r in records]


def _count(conn: psycopg.Connection[Any], query: str, *params: Any) -> int:
    row = conn.execute(query, params).fetchone()
    assert row is not None
    return int(row[0])


def _events(conn: psycopg.Connection[Any], label: str, stage: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT outcome, count(*) FROM ingest_event WHERE run_label = %s AND stage = %s GROUP BY 1",
        (label, stage),
    ).fetchall()
    return {r[0]: int(r[1]) for r in rows}


# -- load -------------------------------------------------------------------------------


def test_load_is_idempotent_and_keeps_distinct_provenance(conn: Any, data_dir: Path) -> None:
    sel = _selection(data_dir)
    first = load_selection(conn, sel, data_dir, "L1")
    assert [d.outcome for d in first] == ["created"] * 5
    # identical bytes at two URLs: one raw object, two sources, fetches and versions
    assert _count(conn, "SELECT count(*) FROM raw_object") == 4
    assert _count(conn, "SELECT count(*) FROM source") == 5
    assert _count(conn, "SELECT count(*) FROM fetch_log WHERE crawl_run_id = %s", RUN) == 5
    assert _count(conn, "SELECT count(*) FROM document_version") == 5
    assert _count(conn, "SELECT count(*) FROM raw_object WHERE storage_uri LIKE '/%%'") == 0
    second = load_selection(conn, sel, data_dir, "L2")
    assert [d.outcome for d in second] == ["reused"] * 5
    assert _count(conn, "SELECT count(*) FROM fetch_log") == 5
    assert _events(conn, "L2", "load") == {"reused": 5}


def test_load_refuses_a_manifest_that_changed(conn: Any, data_dir: Path) -> None:
    selection = _selection(data_dir)
    manifest = data_dir / "manifests" / RUN / "manifest.jsonl"
    manifest.write_text(manifest.read_text().replace('"depth":0', '"depth":1', 1))
    with pytest.raises(LoadError, match="checksum"):
        load_selection(conn, selection, data_dir, "L")
    assert _count(conn, "SELECT count(*) FROM source") == 0


def test_load_records_a_missing_object_as_failed(conn: Any, data_dir: Path) -> None:
    sel = _selection(data_dir)
    RawStore(data_dir).path_for(sel[0].raw_sha256).unlink()
    results = load_selection(conn, sel, data_dir, "L")
    assert results[0].outcome == "failed"
    assert "missing" in results[0].detail
    assert _events(conn, "L", "load") == {"failed": 1, "created": 4}


# -- parse ------------------------------------------------------------------------------


def _loaded(conn: Any, data_dir: Path) -> list[Any]:
    sel = _selection(data_dir)
    load_selection(conn, sel, data_dir, "load")
    return selection_doc_versions(conn, sel)


def test_parse_resumes_after_interruption_without_duplicates(conn: Any, data_dir: Path) -> None:
    docs = _loaded(conn, data_dir)
    store = RawStore(data_dir)
    interrupted = FakeParser(interrupt_on="Library")
    with pytest.raises(KeyboardInterrupt):
        parse_stage(conn, docs, lambda: interrupted, store, "P1", log=lambda _: None)
    assert _count(conn, "SELECT count(*) FROM parse_revision") == 1  # hostel, committed
    parser = FakeParser()
    report = parse_stage(conn, docs, lambda: parser, store, "P2", log=lambda _: None)
    assert report.outcomes == {"reused": 1, "created": 2, "quarantined": 1, "failed": 1}
    assert _count(conn, "SELECT count(*) FROM parse_revision") == 4
    again = parse_stage(conn, docs, lambda: FakeParser(), store, "P3", log=lambda _: None)
    assert again.outcomes == {"reused": 4, "failed": 1}  # failures are retried, not hidden
    assert _count(conn, "SELECT count(*) FROM parse_revision") == 4


def test_failures_and_quarantine_are_explicit_outcomes(conn: Any, data_dir: Path) -> None:
    docs = _loaded(conn, data_dir)
    parse_stage(conn, docs, FakeParser, RawStore(data_dir), "P", log=lambda _: None)
    failed = conn.execute(
        "SELECT detail->>'error' FROM ingest_event WHERE run_label = 'P' AND outcome = 'failed'"
    ).fetchall()
    assert len(failed) == 1
    assert "synthetic unreadable document" in failed[0][0]
    assert _count(conn, "SELECT count(*) FROM parse_revision WHERE quality = 'quarantined'") == 1
    # every selected document has exactly one parse outcome in the run
    assert _count(
        conn,
        "SELECT count(DISTINCT doc_version_id) FROM ingest_event"
        " WHERE run_label = 'P' AND stage = 'parse'",
    ) == len(docs)


def test_changed_parse_config_adds_revisions_beside_old_ones(conn: Any, data_dir: Path) -> None:
    docs = _loaded(conn, data_dir)
    store = RawStore(data_dir)
    parse_stage(conn, docs, lambda: FakeParser("c1"), store, "P1", log=lambda _: None)
    old = conn.execute(
        "SELECT parse_revision_id, norm_hash FROM parse_revision ORDER BY 1"
    ).fetchall()
    parse_stage(conn, docs, lambda: FakeParser("c2"), store, "P2", log=lambda _: None)
    assert _count(conn, "SELECT count(*) FROM parse_revision") == 8
    assert (
        conn.execute(
            "SELECT parse_revision_id, norm_hash FROM parse_revision"
            " WHERE parse_revision_id <= %s ORDER BY 1",
            (old[-1][0],),
        ).fetchall()
        == old
    )


# -- chunk, embed, snapshot, search -----------------------------------------------------


def _build(
    conn: Any,
    data_dir: Path,
    settings: IngestSettings,
    encoder: FakeEncoder,
    label: str = "snap",
    publish: bool = True,
) -> tuple[Any, dict[int, tuple[int, str]]]:
    docs = _loaded(conn, data_dir)
    parser = FakeParser()
    parse_stage(conn, docs, lambda: parser, RawStore(data_dir), label, log=lambda _: None)
    revisions = current_revisions(conn, docs, parser.name, parser.version, parser.config_hash)
    titles = {d.doc_version_id: "Synthetic" for d in docs}
    _, chunking_id = chunk_stage(conn, revisions, titles, settings, label)
    _, embedding_id = embed_stage(
        conn, revisions, chunking_id, encoder, label, {}, log=lambda _: None
    )
    report = snapshot_stage(
        conn, label, revisions, chunking_id, embedding_id, settings, label, publish
    )
    return report, revisions


def test_end_to_end_snapshot_and_search(conn: Any, data_dir: Path) -> None:
    encoder = FakeEncoder()
    settings = IngestSettings(max_quarantine_fraction=0.5)
    report, _ = _build(conn, data_dir, settings, encoder)
    assert report.ok, report.problems
    assert report.members == 3  # quarantined and failed documents are not members
    assert report.quarantined_excluded == 1
    assert report.chunks == report.embedded_chunks > 0
    assert set(report.not_applicable) == {"i7_relation_cycles", "high_risk_family_loss"}
    snapshot = SnapshotId(report.snapshot_id)
    assert _count(conn, "SELECT current_snapshot FROM app_state") == snapshot

    # the step list and its condition stay in one chunk, under its heading path
    proc = conn.execute("SELECT header_det, body FROM chunk WHERE body LIKE '%%HX101%%'").fetchall()
    assert len(proc) == 1
    assert proc[0][0] == "Synthetic > Hostel procedure"
    assert "2. Pay at the counter" in proc[0][1]
    assert "However, changes are frozen" in proc[0][1]

    fts = search_text(conn, snapshot, "pay at the counter", params=SearchParams(channels=("fts",)))
    assert fts.status is OperatorStatus.OK
    top = fts.items[0]
    assert "counter" in top.text
    assert top.citation.canonical_url == "https://www.nitt.edu/hostel/"
    assert top.citation.page_start == 1
    assert top.answer_state is AnswerState.UNKNOWN
    assert top.unresolved_conditions == ("validity_metadata_not_extracted",)

    ident = search_text(conn, snapshot, "form HX101", params=SearchParams(channels=("identifier",)))
    assert ident.items[0].evidence_id == top.evidence_id
    assert ident.diagnostics["query_identifiers"] == "HX101"

    dense = search_text(
        conn, snapshot, "library books", encoder=encoder, params=SearchParams(channels=("dense",))
    )
    assert "library" in dense.items[0].text.lower()

    hybrid = search_text(conn, snapshot, "warden form", encoder=encoder)
    assert hybrid.status is OperatorStatus.OK
    assert any(s.channel == "rrf" for s in hybrid.items[0].scores)

    absent = search_text(conn, snapshot, "zzzqqq", params=SearchParams(channels=("fts",)))
    assert absent.status is OperatorStatus.NOT_FOUND
    assert absent.items == ()

    wrong = search_text(conn, snapshot, "library", encoder=FakeEncoder(revision="2"))
    assert wrong.status is OperatorStatus.ERROR
    assert "embedding config" in (wrong.error or "")

    bootstrap = search_text(conn, SnapshotId(1), "library", params=SearchParams(channels=("fts",)))
    assert bootstrap.status is OperatorStatus.ERROR


def test_rerun_reuses_everything_and_new_config_never_touches_the_published_snapshot(
    conn: Any, data_dir: Path
) -> None:
    encoder = FakeEncoder()
    settings = IngestSettings(max_quarantine_fraction=0.5)
    first, _ = _build(conn, data_dir, settings, encoder)
    counts = [
        _count(conn, f"SELECT count(*) FROM {t}")
        for t in ("parse_revision", "chunk", "chunk_embedding")
    ]
    _build(conn, data_dir, settings, encoder, label="snap")  # rerun: all reused
    assert counts == [
        _count(conn, f"SELECT count(*) FROM {t}")
        for t in ("parse_revision", "chunk", "chunk_embedding")
    ]
    assert _events(conn, "snap", "chunk")["reused"] == 3

    before = search_text(conn, SnapshotId(first.snapshot_id), "warden", encoder=encoder)
    changed = IngestSettings(max_quarantine_fraction=0.5, chunk=ChunkSettings(target_words=3))
    second, _ = _build(
        conn, data_dir, changed, FakeEncoder(revision="2"), label="snap-v2", publish=False
    )
    assert second.ok
    assert _count(conn, "SELECT count(*) FROM chunking_config") == 2
    assert _count(conn, "SELECT count(*) FROM embedding_config") == 2
    after = search_text(conn, SnapshotId(first.snapshot_id), "warden", encoder=encoder)
    assert [i.evidence_id for i in after.items] == [i.evidence_id for i in before.items]


def test_embedding_resumes_after_interruption(conn: Any, data_dir: Path) -> None:
    docs = _loaded(conn, data_dir)
    parser = FakeParser()
    parse_stage(conn, docs, lambda: parser, RawStore(data_dir), "E", log=lambda _: None)
    revisions = current_revisions(conn, docs, parser.name, parser.version, parser.config_hash)
    _, chunking_id = chunk_stage(conn, revisions, {}, IngestSettings(), "E")
    with pytest.raises(KeyboardInterrupt):
        embed_stage(
            conn, revisions, chunking_id, FakeEncoder(fail_after=1), "E", {}, log=lambda _: None
        )
    partial = _count(conn, "SELECT count(*) FROM chunk_embedding")
    assert 0 < partial < _count(conn, "SELECT count(*) FROM chunk")
    report, _ = embed_stage(
        conn, revisions, chunking_id, FakeEncoder(), "E2", {}, log=lambda _: None
    )
    assert report.outcomes["reused"] == 1
    assert _count(conn, "SELECT count(*) FROM chunk_embedding") == _count(
        conn, "SELECT count(*) FROM chunk"
    )


def test_invalid_snapshot_stays_staging(conn: Any, data_dir: Path) -> None:
    report, _ = _build(
        conn, data_dir, IngestSettings(max_quarantine_fraction=0.1), FakeEncoder(), label="strict"
    )
    assert not report.ok
    assert any("quarantine" in p for p in report.problems)
    state = conn.execute(
        "SELECT state FROM snapshot WHERE snapshot_id = %s", (report.snapshot_id,)
    ).fetchone()
    assert state == ("staging",)
    assert _count(conn, "SELECT current_snapshot FROM app_state") == 1


def test_parse_settings_default_keeps_accurate_tables() -> None:
    assert ParseSettings().table_mode == "accurate"


def test_identical_chunks_of_a_new_chunking_config_reuse_vectors(conn: Any, data_dir: Path) -> None:
    settings = IngestSettings(max_quarantine_fraction=0.5)
    _, revisions = _build(conn, data_dir, settings, FakeEncoder())
    before = _count(conn, "SELECT count(*) FROM chunk_embedding")
    v3 = ChunkSettings(
        chunker_version="nitt-chunk-v3",
        max_tokens=1000,
        token_counter="test-bow@1",  # noqa: S106 - a tokenizer name, not a credential
        table_id_columns=1,
    )

    def count(header: str, body: str) -> int:
        return len(f"{header}\n\n{body}".split())

    titles = dict.fromkeys(revisions, "Synthetic")  # as in _build
    report, chunking_id = chunk_stage(
        conn, revisions, titles, IngestSettings(chunk=v3), "v3", count_tokens=count
    )
    assert report.outcomes["created"] == 3
    params = conn.execute(
        "SELECT params FROM chunking_config WHERE chunking_config_id = %s", (chunking_id,)
    ).fetchone()[0]
    assert params["max_tokens"] == 1000
    encoder = FakeEncoder()
    embed_report, _ = embed_stage(
        conn, revisions, chunking_id, encoder, "v3", {}, log=lambda _: None
    )
    new_chunks = _count(
        conn, f"SELECT count(*) FROM chunk WHERE chunking_config_id = {int(chunking_id)}"
    )
    # same blocks, titles and limits not reached: every v3 chunk equals a v2 chunk
    assert embed_report.detail["copied_vectors"] == new_chunks
    assert embed_report.detail["new_vectors"] == 0
    assert encoder.batches == 0
    assert _count(conn, "SELECT count(*) FROM chunk_embedding") == before + new_chunks
    mismatched = _count(
        conn,
        "SELECT count(*) FROM chunk a JOIN chunk b ON a.parse_revision_id = b.parse_revision_id"
        " AND a.header_det = b.header_det AND a.body = b.body AND a.chunk_id <> b.chunk_id"
        " JOIN chunk_embedding ea ON ea.chunk_id = a.chunk_id"
        " JOIN chunk_embedding eb ON eb.chunk_id = b.chunk_id"
        "  AND eb.embedding_config_id = ea.embedding_config_id"
        " WHERE ea.embedding <> eb.embedding",
    )
    assert mismatched == 0
