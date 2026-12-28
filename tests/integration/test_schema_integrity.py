"""Referential integrity of the evidence and snapshot schema."""

from __future__ import annotations

import pytest
from psycopg import errors

from tests.factories import (
    Conn,
    add_member,
    create_staging_snapshot,
    insert_block,
    insert_chunking_config,
    insert_document,
    insert_parse_revision,
    one,
    sha,
)

pytestmark = pytest.mark.db


def _two_revisions(db: Conn) -> tuple[int, int, int]:
    doc = insert_document(db)
    return (
        doc.doc_version_id,
        insert_parse_revision(db, doc.doc_version_id, "1"),
        insert_parse_revision(db, doc.doc_version_id, "2"),
    )


def test_pgvector_extension_is_installed(db: Conn) -> None:
    assert one(db, "SELECT count(*) FROM pg_extension WHERE extname = 'vector'") == 1


def test_block_dependency_cannot_cross_parse_revisions(db: Conn) -> None:
    _, rev1, rev2 = _two_revisions(db)
    a, b = insert_block(db, rev1, 0), insert_block(db, rev2, 0)
    with pytest.raises(errors.ForeignKeyViolation):
        db.execute(
            "INSERT INTO block_dependency (block_id, depends_on_block_id, parse_revision_id, kind)"
            " VALUES (%s, %s, %s, 'step_list')",
            (a, b, rev1),
        )


def test_parent_block_must_be_in_the_same_revision(db: Conn) -> None:
    _, rev1, rev2 = _two_revisions(db)
    parent = insert_block(db, rev1, 0)
    with pytest.raises(errors.ForeignKeyViolation):
        insert_block(db, rev2, 0, parent=parent)


def test_chunk_block_cannot_cross_parse_revisions(db: Conn) -> None:
    _, rev1, rev2 = _two_revisions(db)
    foreign_block = insert_block(db, rev2, 0)
    config = insert_chunking_config(db)
    chunk_id = one(
        db,
        "INSERT INTO chunk (parse_revision_id, chunking_config_id, ord, header_det, body)"
        " VALUES (%s, %s, 0, 'h', 'b') RETURNING chunk_id",
        (rev1, config),
    )
    with pytest.raises(errors.ForeignKeyViolation):
        db.execute(
            "INSERT INTO chunk_block (chunk_id, block_id, parse_revision_id, ord)"
            " VALUES (%s, %s, %s, 0)",
            (chunk_id, foreign_block, rev1),
        )


def test_chunk_without_blocks_is_rejected_at_commit(db: Conn) -> None:
    _, rev1, _ = _two_revisions(db)
    db.execute(
        "INSERT INTO chunk (parse_revision_id, chunking_config_id, ord, header_det, body)"
        " VALUES (%s, %s, 0, 'h', 'b')",
        (rev1, insert_chunking_config(db)),
    )
    with pytest.raises(errors.RaiseException, match="has no blocks"):
        db.execute("SET CONSTRAINTS ALL IMMEDIATE")


def test_membership_doc_version_must_match_the_parse_revision(db: Conn) -> None:
    _, rev1, _ = _two_revisions(db)
    other = insert_document(db, url="https://www.nitt.edu/other")
    with pytest.raises(errors.ForeignKeyViolation):
        add_member(db, create_staging_snapshot(db), other.doc_version_id, rev1)


def test_one_parse_revision_per_document_per_snapshot(db: Conn) -> None:
    doc_version_id, rev1, rev2 = _two_revisions(db)
    snap = create_staging_snapshot(db)
    add_member(db, snap, doc_version_id, rev1)
    with pytest.raises(errors.UniqueViolation):
        add_member(db, snap, doc_version_id, rev2)


def test_document_version_first_fetch_must_match_source_and_bytes(db: Conn) -> None:
    a = insert_document(db, url="https://www.nitt.edu/a")
    b = insert_document(db, url="https://www.nitt.edu/b", content="other")
    with pytest.raises(errors.ForeignKeyViolation):
        db.execute(
            "INSERT INTO document_version"
            " (source_id, raw_sha256, first_fetch_id, first_observed_at)"
            " SELECT %s, %s, fetch_id, fetched_at FROM fetch_log WHERE fetch_id = %s",
            (a.source_id, b.raw_sha256, b.fetch_id),
        )


def test_first_observed_at_must_equal_the_first_fetch_time(db: Conn) -> None:
    doc = insert_document(db)
    digest = sha("new bytes")
    db.execute(
        "INSERT INTO raw_object (sha256, byte_size, media_type, storage_uri)"
        " VALUES (%s, 1, 'text/html', 'file:///x')",
        (digest,),
    )
    fetch_id = one(
        db,
        "INSERT INTO fetch_log (source_id, fetched_at, raw_sha256) VALUES (%s, now(), %s)"
        " RETURNING fetch_id",
        (doc.source_id, digest),
    )
    with pytest.raises(errors.RaiseException, match="first_observed_at"):
        db.execute(
            "INSERT INTO document_version"
            " (source_id, raw_sha256, first_fetch_id, first_observed_at)"
            " VALUES (%s, %s, %s, now() - interval '1 day')",
            (doc.source_id, digest, fetch_id),
        )


def test_bbox_has_four_coordinates(db: Conn) -> None:
    _, rev1, _ = _two_revisions(db)
    with pytest.raises(errors.CheckViolation):
        db.execute(
            "INSERT INTO block (parse_revision_id, ord, type, text, block_hash, bbox)"
            " VALUES (%s, 0, 'p', 't', %s, ARRAY[1, 2, 3]::real[])",
            (rev1, sha("x")),
        )
