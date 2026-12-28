"""Minimal row builders for database tests. Plain SQL, no business logic."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import psycopg

Conn = psycopg.Connection[tuple[Any, ...]]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def one(conn: Conn, query: str, params: tuple[Any, ...] = ()) -> Any:
    """Run a query that returns exactly one row and return its first column."""
    row = conn.execute(query.encode(), params).fetchone()
    assert row is not None, query
    return row[0]


@dataclass(frozen=True)
class Doc:
    source_id: int
    fetch_id: int
    doc_version_id: int
    raw_sha256: str


def insert_document(conn: Conn, url: str = "https://www.nitt.edu/a", content: str = "v1") -> Doc:
    digest = sha(url + content)
    conn.execute(
        "INSERT INTO raw_object (sha256, byte_size, media_type, storage_uri)"
        " VALUES (%s, %s, 'text/html', %s) ON CONFLICT DO NOTHING",
        (digest, len(content), f"file:///raw/{digest}"),
    )
    source_id = conn.execute(
        "INSERT INTO source (canonical_url, host, source_class, max_interval)"
        " VALUES (%s, 'www.nitt.edu', 'static_page', interval '14 days')"
        " ON CONFLICT (canonical_url) DO UPDATE SET host = EXCLUDED.host RETURNING source_id",
        (url,),
    ).fetchone()
    assert source_id is not None
    fetch = conn.execute(
        "INSERT INTO fetch_log (source_id, fetched_at, http_status, raw_sha256, final_url)"
        " VALUES (%s, now(), 200, %s, %s) RETURNING fetch_id, fetched_at",
        (source_id[0], digest, url),
    ).fetchone()
    assert fetch is not None
    doc_version_id = one(
        conn,
        "INSERT INTO document_version (source_id, raw_sha256, first_fetch_id, first_observed_at)"
        " VALUES (%s, %s, %s, %s) RETURNING doc_version_id",
        (source_id[0], digest, fetch[0], fetch[1]),
    )
    return Doc(source_id[0], fetch[0], doc_version_id, digest)


def insert_parse_revision(conn: Conn, doc_version_id: int, parser_version: str = "1") -> int:
    return int(
        one(
            conn,
            "INSERT INTO parse_revision"
            " (doc_version_id, parser, parser_version, config_hash, norm_hash, quality)"
            " VALUES (%s, 'docling', %s, %s, %s, 'ok') RETURNING parse_revision_id",
            (doc_version_id, parser_version, sha("cfg"), sha(f"norm{doc_version_id}")),
        )
    )


def insert_block(conn: Conn, parse_revision_id: int, ord_: int, parent: int | None = None) -> int:
    return int(
        one(
            conn,
            "INSERT INTO block (parse_revision_id, ord, type, text, page, block_hash,"
            " parent_block_id) VALUES (%s, %s, 'paragraph', %s, 1, %s, %s) RETURNING block_id",
            (parse_revision_id, ord_, f"text {ord_}", sha(f"{parse_revision_id}:{ord_}"), parent),
        )
    )


def insert_chunking_config(conn: Conn, version: str = "chunker-1") -> int:
    return int(
        one(
            conn,
            "INSERT INTO chunking_config (chunker_version) VALUES (%s)"
            " RETURNING chunking_config_id",
            (version,),
        )
    )


def insert_chunk(
    conn: Conn, parse_revision_id: int, chunking_config_id: int, block_ids: list[int]
) -> int:
    chunk_id = int(
        one(
            conn,
            "INSERT INTO chunk (parse_revision_id, chunking_config_id, ord, header_det, body)"
            " VALUES (%s, %s, 0, 'header', 'body') RETURNING chunk_id",
            (parse_revision_id, chunking_config_id),
        )
    )
    for i, block_id in enumerate(block_ids):
        conn.execute(
            "INSERT INTO chunk_block (chunk_id, block_id, parse_revision_id, ord)"
            " VALUES (%s, %s, %s, %s)",
            (chunk_id, block_id, parse_revision_id, i),
        )
    return chunk_id


def insert_embedding_config(conn: Conn, model_id: str = "test-embedder", dims: int = 3) -> int:
    return int(
        one(
            conn,
            "INSERT INTO embedding_config (model_id, model_revision, dims, normalized,"
            " max_input_tokens, input_template, config_hash)"
            " VALUES (%s, 'rev-1', %s, true, 512, 'header_body', %s)"
            " RETURNING embedding_config_id",
            (model_id, dims, sha(f"{model_id}:{dims}")),
        )
    )


def create_staging_snapshot(
    conn: Conn,
    chunking_config_id: int | None = None,
    parent_id: int | None = None,
    embedding_config_id: int | None = None,
) -> int:
    snapshot_id = int(
        one(
            conn,
            "INSERT INTO snapshot (state, chunking_config_id, parent_id)"
            " VALUES ('staging', %s, %s) RETURNING snapshot_id",
            (chunking_config_id, parent_id),
        )
    )
    if embedding_config_id is not None:
        conn.execute(
            "INSERT INTO snapshot_embedding_config (snapshot_id, embedding_config_id)"
            " VALUES (%s, %s)",
            (snapshot_id, embedding_config_id),
        )
    return snapshot_id


def add_member(conn: Conn, snapshot_id: int, doc_version_id: int, parse_revision_id: int) -> None:
    conn.execute(
        "INSERT INTO snapshot_parse_revision (snapshot_id, doc_version_id, parse_revision_id)"
        " VALUES (%s, %s, %s)",
        (snapshot_id, doc_version_id, parse_revision_id),
    )


def publish(conn: Conn, snapshot_id: int) -> None:
    """Test helper only: flip a staging snapshot to published and make it current.

    The real publication job with validation lives in ingest/publish.py.
    """
    conn.execute(
        "UPDATE snapshot SET state = 'published', published_at = now() WHERE snapshot_id = %s",
        (snapshot_id,),
    )
    conn.execute("UPDATE app_state SET current_snapshot = %s", (snapshot_id,))
