"""I1: raw bytes, document versions and derived evidence rows are immutable.

UPDATE is rejected for every role, DELETE only
works on the restricted GC maintenance path, and grants stop app/ingest roles first.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from psycopg import errors

from tests.factories import (
    Conn,
    add_member,
    create_staging_snapshot,
    insert_block,
    insert_chunk,
    insert_chunking_config,
    insert_document,
    insert_parse_revision,
    one,
)

pytestmark = pytest.mark.db

# table -> a column that UPDATE ... SET col = col can touch
IMMUTABLE_TABLES = {
    "raw_object": "media_type",
    "fetch_log": "http_status",
    "document_version": "first_observed_at",
    "parse_revision": "quality",
    "block": "text",
    "block_dependency": "kind",
    "chunking_config": "chunker_version",
    "chunk": "body",
    "chunk_block": "ord",
}


@dataclass(frozen=True)
class Chain:
    doc_version_id: int
    parse_revision_id: int


@pytest.fixture
def chain(db: Conn) -> Chain:
    """One row in every immutable table."""
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    b1 = insert_block(db, rev, 0)
    b2 = insert_block(db, rev, 1, parent=b1)
    db.execute(
        "INSERT INTO block_dependency (block_id, depends_on_block_id, parse_revision_id, kind)"
        " VALUES (%s, %s, %s, 'condition_exception')",
        (b2, b1, rev),
    )
    insert_chunk(db, rev, insert_chunking_config(db), [b1, b2])
    db.execute("SET CONSTRAINTS ALL IMMEDIATE")
    return Chain(doc.doc_version_id, rev)


@pytest.mark.parametrize(("table", "column"), sorted(IMMUTABLE_TABLES.items()))
@pytest.mark.usefixtures("chain")
def test_update_is_rejected_even_for_the_owner(db: Conn, table: str, column: str) -> None:
    with pytest.raises(errors.RaiseException, match="I1: UPDATE"):
        db.execute(f"UPDATE {table} SET {column} = {column}".encode())


@pytest.mark.parametrize("table", sorted(IMMUTABLE_TABLES))
@pytest.mark.usefixtures("chain")
def test_delete_is_rejected_outside_maintenance(db: Conn, table: str) -> None:
    with pytest.raises(errors.RaiseException, match="I1: DELETE"):
        db.execute(f"DELETE FROM {table}".encode())


@pytest.mark.parametrize("table", sorted(IMMUTABLE_TABLES))
def test_truncate_is_rejected(db: Conn, table: str) -> None:
    with pytest.raises(errors.RaiseException, match="TRUNCATE"):
        db.execute(f"TRUNCATE {table} CASCADE".encode())


@pytest.mark.usefixtures("chain")
def test_ingest_role_appends_but_cannot_update_or_delete(db: Conn) -> None:
    db.execute("SET ROLE nitt_ingest")
    insert_document(db, url="https://www.nitt.edu/by-ingest")  # append works
    db.execute("SAVEPOINT s")
    with pytest.raises(errors.InsufficientPrivilege):
        db.execute("UPDATE document_version SET first_observed_at = first_observed_at")
    db.execute("ROLLBACK TO SAVEPOINT s")
    db.execute("SELECT set_config('nitt.maintenance_mode', 'gc', true)")
    with pytest.raises(errors.InsufficientPrivilege):
        db.execute("DELETE FROM parse_revision")


def test_app_role_is_read_only(db: Conn) -> None:
    db.execute("SET ROLE nitt_app")
    assert one(db, "SELECT count(*) FROM snapshot") >= 1
    with pytest.raises(errors.InsufficientPrivilege):
        insert_document(db, url="https://www.nitt.edu/by-app")


def test_same_raw_file_for_same_source_is_one_version(db: Conn) -> None:
    doc = insert_document(db)
    with pytest.raises(errors.UniqueViolation):
        db.execute(
            "INSERT INTO document_version (source_id, raw_sha256, first_fetch_id,"
            " first_observed_at) SELECT source_id, raw_sha256, fetch_id, fetched_at"
            " FROM fetch_log WHERE fetch_id = %s",
            (doc.fetch_id,),
        )


def test_unchanged_file_can_be_reparsed_as_a_new_revision(db: Conn) -> None:
    doc = insert_document(db)
    first = insert_parse_revision(db, doc.doc_version_id, parser_version="1")
    second = insert_parse_revision(db, doc.doc_version_id, parser_version="2")
    assert first != second


def _enter_gc(db: Conn) -> None:
    db.execute("SET ROLE nitt_maintenance")
    db.execute("SELECT set_config('nitt.maintenance_mode', 'gc', true)")


def test_gc_path_deletes_an_unreferenced_row(db: Conn) -> None:
    doc = insert_document(db)
    orphan = insert_parse_revision(db, doc.doc_version_id)
    _enter_gc(db)
    db.execute("DELETE FROM parse_revision WHERE parse_revision_id = %s", (orphan,))
    assert (
        one(db, "SELECT count(*) FROM parse_revision WHERE parse_revision_id = %s", (orphan,)) == 0
    )


def test_gc_path_cannot_delete_a_row_a_snapshot_references(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    add_member(db, create_staging_snapshot(db), doc.doc_version_id, rev)
    _enter_gc(db)
    with pytest.raises(errors.ForeignKeyViolation):
        db.execute("DELETE FROM parse_revision WHERE parse_revision_id = %s", (rev,))


def test_gc_path_still_cannot_update(db: Conn, chain: Chain) -> None:
    _enter_gc(db)
    with pytest.raises((errors.RaiseException, errors.InsufficientPrivilege)):
        db.execute(
            "UPDATE parse_revision SET quality = 'quarantined' WHERE parse_revision_id = %s",
            (chain.parse_revision_id,),
        )


def test_maintenance_role_without_gc_mode_cannot_delete(db: Conn) -> None:
    doc = insert_document(db)
    orphan = insert_parse_revision(db, doc.doc_version_id)
    db.execute("SET ROLE nitt_maintenance")
    with pytest.raises(errors.RaiseException, match="I1: DELETE"):
        db.execute("DELETE FROM parse_revision WHERE parse_revision_id = %s", (orphan,))


def test_gc_mode_without_maintenance_role_cannot_delete(db: Conn) -> None:
    """The session setting alone is not enough: a non-maintenance role is refused."""
    doc = insert_document(db)
    orphan = insert_parse_revision(db, doc.doc_version_id)
    db.execute("GRANT DELETE ON parse_revision TO nitt_ingest")  # rolled back with the test
    db.execute("SET ROLE nitt_ingest")
    db.execute("SELECT set_config('nitt.maintenance_mode', 'gc', true)")
    with pytest.raises(errors.RaiseException, match="I1: DELETE"):
        db.execute("DELETE FROM parse_revision WHERE parse_revision_id = %s", (orphan,))
