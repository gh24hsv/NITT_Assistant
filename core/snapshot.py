"""Snapshot pinning and snapshot-scoped reads (I2).

A request calls `pin_current_snapshot` once and then passes the returned id
explicitly to every read. No function here reads "the current snapshot" implicitly
except `pin_current_snapshot` itself. Publication (staging -> published, moving
app_state) belongs to the ingest side, not here.
"""

from __future__ import annotations

from typing import Any

import psycopg

from contracts.ids import ChunkingConfigId, DocVersionId, ParseRevisionId, SnapshotId
from contracts.snapshot import Snapshot, SnapshotDocument, SnapshotState


class SnapshotError(Exception):
    """Base class for snapshot errors."""


class NoCurrentSnapshotError(SnapshotError):
    """app_state is missing or does not point at a published snapshot (bootstrap not run)."""


class SnapshotNotFoundError(SnapshotError):
    """The requested snapshot id does not exist."""


def pin_current_snapshot(conn: psycopg.Connection[Any]) -> SnapshotId:
    """Return the id of the current published snapshot, to be used for a whole request."""
    row = conn.execute(
        "SELECT s.snapshot_id FROM app_state a"
        " JOIN snapshot s ON s.snapshot_id = a.current_snapshot"
        " WHERE s.state = 'published'"
    ).fetchone()
    if row is None:
        raise NoCurrentSnapshotError("no published current snapshot; run migrations (bootstrap)")
    return SnapshotId(row[0])


def get_snapshot(conn: psycopg.Connection[Any], snapshot_id: SnapshotId) -> Snapshot:
    """Return one snapshot's metadata."""
    row = conn.execute(
        "SELECT snapshot_id, state, created_at, published_at, parent_id, chunking_config_id,"
        " label, pinned_by FROM snapshot WHERE snapshot_id = %s",
        (snapshot_id,),
    ).fetchone()
    if row is None:
        raise SnapshotNotFoundError(f"snapshot {snapshot_id} does not exist")
    return Snapshot(
        snapshot_id=SnapshotId(row[0]),
        state=SnapshotState(row[1]),
        created_at=row[2],
        published_at=row[3],
        parent_id=None if row[4] is None else SnapshotId(row[4]),
        chunking_config_id=None if row[5] is None else ChunkingConfigId(row[5]),
        label=row[6],
        pinned_by=tuple(row[7]),
    )


def list_documents(
    conn: psycopg.Connection[Any], snapshot_id: SnapshotId
) -> list[SnapshotDocument]:
    """Return the document versions in a snapshot with the parse revision it selects for each.

    Raises SnapshotNotFoundError for an unknown id rather than returning an empty list.
    """
    get_snapshot(conn, snapshot_id)
    rows = conn.execute(
        "SELECT doc_version_id, parse_revision_id FROM snapshot_parse_revision"
        " WHERE snapshot_id = %s ORDER BY doc_version_id",
        (snapshot_id,),
    ).fetchall()
    return [
        SnapshotDocument(doc_version_id=DocVersionId(r[0]), parse_revision_id=ParseRevisionId(r[1]))
        for r in rows
    ]
