"""Snapshot-scoped retrieval representations (I2).

Every retrieval channel starts from ``get_representation(conn, snapshot_id)`` and restricts
itself with ``SNAPSHOT_CHUNKS``: only chunks of the parse revisions the snapshot selects,
built by the snapshot's chunking config, and only vectors of its embedding config. A chunk
or vector from another representation can therefore never enter one retrieval execution.
"""

from __future__ import annotations

from typing import Any

import psycopg

from contracts.ids import ChunkId, ChunkingConfigId, EmbeddingConfigId, SnapshotId
from contracts.representation import RetrievalRepresentation
from core.snapshot import get_snapshot


class RepresentationMissingError(LookupError):
    """The snapshot has no chunking or embedding config (e.g. the empty bootstrap snapshot)."""


# Chunks a snapshot serves. Parameters: %(snapshot_id)s, %(chunking_config_id)s.
SNAPSHOT_CHUNKS = (
    "SELECT c.chunk_id, c.parse_revision_id, spr.doc_version_id"
    " FROM snapshot_parse_revision spr"
    " JOIN chunk c ON c.parse_revision_id = spr.parse_revision_id"
    "  AND c.chunking_config_id = %(chunking_config_id)s"
    " WHERE spr.snapshot_id = %(snapshot_id)s"
)


def get_representation(
    conn: psycopg.Connection[Any], snapshot_id: SnapshotId
) -> RetrievalRepresentation:
    snapshot = get_snapshot(conn, snapshot_id)
    row = conn.execute(
        "SELECT e.embedding_config_id, e.dims FROM snapshot_embedding_config s"
        " JOIN embedding_config e USING (embedding_config_id) WHERE s.snapshot_id = %s",
        (snapshot_id,),
    ).fetchone()
    if snapshot.chunking_config_id is None or row is None:
        raise RepresentationMissingError(
            f"snapshot {snapshot_id} has no complete retrieval representation"
        )
    return RetrievalRepresentation(
        snapshot_id=snapshot_id,
        chunking_config_id=ChunkingConfigId(snapshot.chunking_config_id),
        embedding_config_id=EmbeddingConfigId(row[0]),
        embedding_dims=row[1],
    )


def _params(rep: RetrievalRepresentation) -> dict[str, int]:
    return {"snapshot_id": rep.snapshot_id, "chunking_config_id": rep.chunking_config_id}


def snapshot_chunk_ids(
    conn: psycopg.Connection[Any], rep: RetrievalRepresentation
) -> list[ChunkId]:
    rows = conn.execute(
        f"SELECT chunk_id FROM ({SNAPSHOT_CHUNKS}) s ORDER BY chunk_id",  # noqa: S608 constant
        _params(rep),
    ).fetchall()
    return [ChunkId(r[0]) for r in rows]


def snapshot_embedded_chunk_ids(
    conn: psycopg.Connection[Any], rep: RetrievalRepresentation
) -> list[ChunkId]:
    """Chunks of the snapshot that have a vector in the snapshot's embedding config."""
    rows = conn.execute(
        f"SELECT s.chunk_id FROM ({SNAPSHOT_CHUNKS}) s"  # noqa: S608 constant
        " JOIN chunk_embedding ce ON ce.chunk_id = s.chunk_id"
        "  AND ce.embedding_config_id = %(embedding_config_id)s ORDER BY s.chunk_id",
        {**_params(rep), "embedding_config_id": rep.embedding_config_id},
    ).fetchall()
    return [ChunkId(r[0]) for r in rows]
