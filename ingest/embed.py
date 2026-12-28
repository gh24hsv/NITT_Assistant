"""Embedding stage: one vector per chunk per embedding config.

Runs in its own process after parsing, so the parser and the embedding model are never in
memory together. Vectors are written per parse revision in one transaction; a revision whose
chunks already have vectors under the config is reused, so an interrupted run resumes where
it stopped and a changed config adds new rows beside the old ones.
"""

from __future__ import annotations

from typing import Any, Protocol

import psycopg
from psycopg.types.json import Jsonb

from contracts.representation import EmbeddingSpec


class DocumentEncoder(Protocol):
    spec: EmbeddingSpec
    config_hash: str

    def embed_documents(self, headers: list[str], bodies: list[str]) -> list[list[float]]: ...


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


def ensure_embedding_config(conn: psycopg.Connection[Any], spec: EmbeddingSpec) -> int:
    conn.execute(
        "INSERT INTO embedding_config (model_id, model_revision, dims, normalized,"
        " max_input_tokens, input_template, params, config_hash)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (config_hash) DO NOTHING",
        (
            spec.model_id,
            spec.model_revision,
            spec.dims,
            spec.normalized,
            spec.max_input_tokens,
            spec.input_template,
            Jsonb(spec.params),
            spec.config_hash(),
        ),
    )
    row = conn.execute(
        "SELECT embedding_config_id FROM embedding_config WHERE config_hash = %s",
        (spec.config_hash(),),
    ).fetchone()
    assert row is not None
    return int(row[0])


def copy_identical_vectors(
    conn: psycopg.Connection[Any],
    parse_revision_id: int,
    chunking_config_id: int,
    embedding_config_id: int,
) -> int:
    """Give each vectorless chunk the vector of an identical chunk (same parse revision,
    header and body) already embedded under the same embedding config, e.g. from another
    chunking config. The embedder input is identical, so recomputing it would only repeat
    work. Returns the number of vectors copied."""
    cur = conn.execute(
        "INSERT INTO chunk_embedding (chunk_id, embedding_config_id, embedding)"
        " SELECT c.chunk_id, %(cfg)s, src.embedding FROM chunk c"
        " CROSS JOIN LATERAL (SELECT e.embedding FROM chunk c2"
        "   JOIN chunk_embedding e ON e.chunk_id = c2.chunk_id"
        "    AND e.embedding_config_id = %(cfg)s"
        "   WHERE c2.parse_revision_id = c.parse_revision_id AND c2.chunk_id <> c.chunk_id"
        "    AND c2.header_det = c.header_det AND c2.body = c.body"
        "   ORDER BY c2.chunk_id LIMIT 1) src"
        " WHERE c.parse_revision_id = %(rev)s AND c.chunking_config_id = %(cc)s"
        "  AND NOT EXISTS (SELECT 1 FROM chunk_embedding x"
        "   WHERE x.chunk_id = c.chunk_id AND x.embedding_config_id = %(cfg)s)",
        {"cfg": embedding_config_id, "rev": parse_revision_id, "cc": chunking_config_id},
    )
    return cur.rowcount


def missing_chunks(
    conn: psycopg.Connection[Any],
    parse_revision_id: int,
    chunking_config_id: int,
    embedding_config_id: int,
) -> list[tuple[int, str, str]]:
    rows = conn.execute(
        "SELECT c.chunk_id, c.header_det, c.body FROM chunk c"
        " LEFT JOIN chunk_embedding e ON e.chunk_id = c.chunk_id"
        "  AND e.embedding_config_id = %s"
        " WHERE c.parse_revision_id = %s AND c.chunking_config_id = %s AND e.chunk_id IS NULL"
        " ORDER BY c.ord",
        (embedding_config_id, parse_revision_id, chunking_config_id),
    ).fetchall()
    return [(int(r[0]), r[1], r[2]) for r in rows]


def insert_vectors(
    conn: psycopg.Connection[Any],
    embedding_config_id: int,
    chunk_ids: list[int],
    vectors: list[list[float]],
) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunk_embedding (chunk_id, embedding_config_id, embedding)"
            " VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING",
            [
                (c, embedding_config_id, vector_literal(v))
                for c, v in zip(chunk_ids, vectors, strict=True)
            ],
        )
