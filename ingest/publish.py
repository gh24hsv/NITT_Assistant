"""Snapshot build, validation and publication (I2).

1. Find or create the staging snapshot for a label; a new one copies the parent's
   membership (rows only, never data) and records the parent.
2. Set the chunking and embedding config and add or replace one parse revision per
   document version.
3. Validate. Checks that cannot apply yet are reported as
   ``not_applicable`` with the reason, never as passed.
4. Publish in one transaction: ``state = published`` and ``app_state.current_snapshot``.
   An invalid snapshot stays staging for inspection; the parent keeps serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import psycopg

from contracts.ids import SnapshotId


class PublishError(Exception):
    """The snapshot failed validation and was not published."""


@dataclass
class ValidationReport:
    snapshot_id: int
    members: int
    parent_members: int
    quarantined_excluded: int
    chunks: int
    embedded_chunks: int
    problems: list[str] = field(default_factory=list)
    not_applicable: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def staging_snapshot(conn: psycopg.Connection[Any], label: str) -> SnapshotId:
    """The staging snapshot with this label, created (copying its parent) if missing."""
    row = conn.execute(
        "SELECT snapshot_id FROM snapshot WHERE label = %s AND state = 'staging'"
        " ORDER BY snapshot_id DESC LIMIT 1",
        (label,),
    ).fetchone()
    if row is not None:
        return SnapshotId(int(row[0]))
    with conn.transaction():
        parent = conn.execute("SELECT current_snapshot FROM app_state").fetchone()
        assert parent is not None
        created = conn.execute(
            "INSERT INTO snapshot (state, parent_id, label) VALUES ('staging', %s, %s)"
            " RETURNING snapshot_id",
            (parent[0], label),
        ).fetchone()
        assert created is not None
        conn.execute(
            "INSERT INTO snapshot_parse_revision (snapshot_id, doc_version_id, parse_revision_id)"
            " SELECT %s, doc_version_id, parse_revision_id FROM snapshot_parse_revision"
            " WHERE snapshot_id = %s",
            (created[0], parent[0]),
        )
    return SnapshotId(int(created[0]))


def set_representation(
    conn: psycopg.Connection[Any],
    snapshot_id: int,
    chunking_config_id: int,
    embedding_config_id: int,
) -> None:
    with conn.transaction():
        conn.execute(
            "UPDATE snapshot SET chunking_config_id = %s WHERE snapshot_id = %s",
            (chunking_config_id, snapshot_id),
        )
        current = conn.execute(
            "SELECT embedding_config_id FROM snapshot_embedding_config WHERE snapshot_id = %s",
            (snapshot_id,),
        ).fetchone()
        if current is not None and current[0] != embedding_config_id:
            conn.execute(
                "DELETE FROM snapshot_embedding_config WHERE snapshot_id = %s", (snapshot_id,)
            )
            current = None
        if current is None:
            conn.execute(
                "INSERT INTO snapshot_embedding_config (snapshot_id, embedding_config_id)"
                " VALUES (%s, %s)",
                (snapshot_id, embedding_config_id),
            )


def set_members(conn: psycopg.Connection[Any], snapshot_id: int, members: dict[int, int]) -> None:
    """Make ``doc_version_id -> parse_revision_id`` members (replacing other revisions)."""
    with conn.transaction():
        for doc_version_id, revision_id in sorted(members.items()):
            row = conn.execute(
                "SELECT parse_revision_id FROM snapshot_parse_revision"
                " WHERE snapshot_id = %s AND doc_version_id = %s",
                (snapshot_id, doc_version_id),
            ).fetchone()
            if row is not None and row[0] == revision_id:
                continue
            if row is not None:
                conn.execute(
                    "DELETE FROM snapshot_parse_revision WHERE snapshot_id = %s"
                    " AND doc_version_id = %s",
                    (snapshot_id, doc_version_id),
                )
            conn.execute(
                "INSERT INTO snapshot_parse_revision (snapshot_id, doc_version_id,"
                " parse_revision_id) VALUES (%s, %s, %s)",
                (snapshot_id, doc_version_id, revision_id),
            )


def validate(
    conn: psycopg.Connection[Any],
    snapshot_id: int,
    quarantined_excluded: int,
    max_coverage_drop: float,
    max_quarantine_fraction: float,
) -> ValidationReport:
    snap = conn.execute(
        "SELECT s.parent_id, s.chunking_config_id, e.embedding_config_id FROM snapshot s"
        " LEFT JOIN snapshot_embedding_config e USING (snapshot_id) WHERE s.snapshot_id = %s",
        (snapshot_id,),
    ).fetchone()
    assert snap is not None
    parent_id, chunking_config_id, embedding_config_id = snap

    def count(query: str, *params: Any) -> int:
        row = conn.execute(query, params).fetchone()
        return int(row[0]) if row else 0

    members = count(
        "SELECT count(*) FROM snapshot_parse_revision WHERE snapshot_id = %s", snapshot_id
    )
    parent_members = (
        count("SELECT count(*) FROM snapshot_parse_revision WHERE snapshot_id = %s", parent_id)
        if parent_id is not None
        else 0
    )
    chunks = count(
        "SELECT count(*) FROM snapshot_parse_revision m JOIN chunk c"
        " ON c.parse_revision_id = m.parse_revision_id AND c.chunking_config_id = %s"
        " WHERE m.snapshot_id = %s",
        chunking_config_id,
        snapshot_id,
    )
    embedded = count(
        "SELECT count(*) FROM snapshot_parse_revision m JOIN chunk c"
        " ON c.parse_revision_id = m.parse_revision_id AND c.chunking_config_id = %s"
        " JOIN chunk_embedding e ON e.chunk_id = c.chunk_id AND e.embedding_config_id = %s"
        " WHERE m.snapshot_id = %s",
        chunking_config_id,
        embedding_config_id,
        snapshot_id,
    )
    report = ValidationReport(
        snapshot_id, members, parent_members, quarantined_excluded, chunks, embedded
    )
    if chunking_config_id is None or embedding_config_id is None:
        report.problems.append("snapshot has no chunking or embedding config")
    not_ok = count(
        "SELECT count(*) FROM snapshot_parse_revision m JOIN parse_revision p"
        " USING (parse_revision_id) WHERE m.snapshot_id = %s AND p.quality <> 'ok'",
        snapshot_id,
    )
    if not_ok:
        report.problems.append(f"{not_ok} members are quarantined parse revisions")
    unchunked = count(
        "SELECT count(*) FROM snapshot_parse_revision m WHERE m.snapshot_id = %s AND NOT EXISTS"
        " (SELECT 1 FROM chunk c WHERE c.parse_revision_id = m.parse_revision_id"
        "  AND c.chunking_config_id = %s)",
        snapshot_id,
        chunking_config_id,
    )
    if unchunked:
        report.problems.append(f"{unchunked} members have no chunks in the snapshot's config")
    if embedded != chunks:
        report.problems.append(f"{chunks - embedded} chunks have no vector in the config")
    if parent_members and members < parent_members * (1 - max_coverage_drop):
        report.problems.append(f"coverage drop {parent_members} -> {members} members")
    considered = members + quarantined_excluded
    if considered and quarantined_excluded / considered > max_quarantine_fraction:
        report.problems.append(
            f"quarantine {quarantined_excluded}/{considered} exceeds {max_quarantine_fraction:.0%}"
        )
    report.not_applicable = {
        "i7_relation_cycles": "no document relations exist yet (metadata is not extracted)",
        "high_risk_family_loss": "no fact families exist yet (fact extraction is not built)",
    }
    return report


def publish(conn: psycopg.Connection[Any], report: ValidationReport) -> None:
    if not report.ok:
        raise PublishError("; ".join(report.problems))
    with conn.transaction():
        conn.execute(
            "UPDATE snapshot SET state = 'published', published_at = now() WHERE snapshot_id = %s",
            (report.snapshot_id,),
        )
        conn.execute("UPDATE app_state SET current_snapshot = %s", (report.snapshot_id,))
