"""I2 (structural part): a request reads one published snapshot, and nothing changes it.

A full concurrency test (many requests during a publication) is not written yet.
"""

from __future__ import annotations

import inspect

import pytest
from psycopg import errors

import core.snapshot as snapshot_module
from contracts.ids import SnapshotId
from contracts.snapshot import SnapshotDocument, SnapshotState
from core.snapshot import (
    SnapshotNotFoundError,
    get_snapshot,
    list_documents,
    pin_current_snapshot,
)
from db.connection import connect
from tests.factories import (
    Conn,
    add_member,
    create_staging_snapshot,
    insert_chunking_config,
    insert_document,
    insert_embedding_config,
    insert_parse_revision,
    one,
    publish,
)

pytestmark = pytest.mark.db


def _published_with_one_doc(db: Conn) -> tuple[int, int, int]:
    """Return (snapshot_id, doc_version_id, parse_revision_id) for a new current snapshot."""
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    snap = create_staging_snapshot(
        db,
        chunking_config_id=insert_chunking_config(db),
        embedding_config_id=insert_embedding_config(db),
    )
    add_member(db, snap, doc.doc_version_id, rev)
    publish(db, snap)
    return snap, doc.doc_version_id, rev


# --- bootstrap ---------------------------------------------------------------------


def test_bootstrap_snapshot_is_published_empty_and_current(fresh_db: str) -> None:
    with connect(fresh_db) as conn:
        snapshot_id = pin_current_snapshot(conn)
        snap = get_snapshot(conn, snapshot_id)
        assert snap.state is SnapshotState.PUBLISHED
        assert snap.label == "bootstrap"
        assert snap.published_at is not None
        assert list_documents(conn, snapshot_id) == []


# --- published snapshots are frozen -----------------------------------------------


def test_membership_of_published_snapshot_cannot_grow(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    other = insert_document(db, url="https://www.nitt.edu/b")
    rev = insert_parse_revision(db, other.doc_version_id)
    with pytest.raises(errors.RaiseException, match="I2: membership of a published"):
        add_member(db, snap, other.doc_version_id, rev)


def test_membership_of_published_snapshot_cannot_shrink(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    with pytest.raises(errors.RaiseException, match="I2: membership of a published"):
        db.execute("DELETE FROM snapshot_parse_revision WHERE snapshot_id = %s", (snap,))


def test_membership_rows_are_never_updated(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    staging = create_staging_snapshot(db)
    add_member(db, staging, doc.doc_version_id, rev)
    with pytest.raises(errors.RaiseException, match="never updated"):
        db.execute("UPDATE snapshot_parse_revision SET snapshot_id = snapshot_id")


def test_published_snapshot_representation_cannot_change(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    other_config = insert_chunking_config(db, version="chunker-2")
    with pytest.raises(errors.RaiseException, match="frozen"):
        db.execute(
            "UPDATE snapshot SET chunking_config_id = %s WHERE snapshot_id = %s",
            (other_config, snap),
        )


def test_published_snapshot_cannot_return_to_staging(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    with pytest.raises(errors.Error):
        db.execute(
            "UPDATE snapshot SET state = 'staging', published_at = NULL WHERE snapshot_id = %s",
            (snap,),
        )


def test_snapshot_with_documents_needs_a_chunking_config_to_publish(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    staging = create_staging_snapshot(db, chunking_config_id=None)
    add_member(db, staging, doc.doc_version_id, rev)
    with pytest.raises(errors.RaiseException, match="no chunking_config_id"):
        publish(db, staging)


def test_snapshot_with_documents_needs_an_embedding_config_to_publish(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    staging = create_staging_snapshot(db, chunking_config_id=insert_chunking_config(db))
    add_member(db, staging, doc.doc_version_id, rev)
    with pytest.raises(errors.RaiseException, match="no embedding config"):
        publish(db, staging)


def test_embedding_config_of_a_published_snapshot_cannot_change(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    other = insert_embedding_config(db, model_id="other")
    with pytest.raises(errors.RaiseException, match="never updated"):
        db.execute(
            "UPDATE snapshot_embedding_config SET embedding_config_id = %s WHERE snapshot_id = %s",
            (other, snap),
        )
    db.rollback()
    snap, _, _ = _published_with_one_doc(db)
    with pytest.raises(errors.RaiseException, match="I2: membership of a published"):
        db.execute("DELETE FROM snapshot_embedding_config WHERE snapshot_id = %s", (snap,))


def test_snapshots_are_created_as_staging(db: Conn) -> None:
    with pytest.raises(errors.RaiseException, match="created as staging"):
        db.execute("INSERT INTO snapshot (state, published_at) VALUES ('published', now())")


def test_staging_snapshot_cannot_be_retired(db: Conn) -> None:
    staging = create_staging_snapshot(db)
    with pytest.raises(errors.Error):
        db.execute(
            "UPDATE snapshot SET state = 'retired', published_at = now() WHERE snapshot_id = %s",
            (staging,),
        )


def test_current_snapshot_cannot_be_retired(db: Conn) -> None:
    current = pin_current_snapshot(db)
    with pytest.raises(errors.RaiseException, match="cannot be retired"):
        db.execute("UPDATE snapshot SET state = 'retired' WHERE snapshot_id = %s", (current,))


def test_previous_snapshot_can_be_retired(db: Conn) -> None:
    previous = pin_current_snapshot(db)
    _published_with_one_doc(db)
    db.execute("UPDATE snapshot SET state = 'retired' WHERE snapshot_id = %s", (previous,))
    assert get_snapshot(db, previous).state is SnapshotState.RETIRED


def test_app_state_only_points_at_published_snapshots(db: Conn) -> None:
    staging = create_staging_snapshot(db)
    with pytest.raises(errors.RaiseException, match="is not published"):
        db.execute("UPDATE app_state SET current_snapshot = %s", (staging,))


def test_app_state_cannot_be_deleted(db: Conn) -> None:
    with pytest.raises(errors.RaiseException, match="cannot be deleted"):
        db.execute("DELETE FROM app_state")


def test_snapshots_are_deleted_only_by_gc(db: Conn) -> None:
    staging = create_staging_snapshot(db)
    with pytest.raises(errors.RaiseException, match="only by garbage collection"):
        db.execute("DELETE FROM snapshot WHERE snapshot_id = %s", (staging,))


def test_gc_cannot_delete_a_published_snapshot(db: Conn) -> None:
    snap, _, _ = _published_with_one_doc(db)
    db.execute("SET ROLE nitt_maintenance")
    db.execute("SELECT set_config('nitt.maintenance_mode', 'gc', true)")
    with pytest.raises(errors.RaiseException, match="published, pinned or current"):
        db.execute("DELETE FROM snapshot WHERE snapshot_id = %s", (snap,))


# --- a pinned request is isolated from later publication --------------------------


def test_pinned_reader_is_unaffected_by_a_concurrent_publication(fresh_db: str) -> None:
    with connect(fresh_db) as writer:
        s1, doc1, rev1 = _published_with_one_doc(writer)
        writer.commit()

    with connect(fresh_db, autocommit=True) as reader:
        pinned = pin_current_snapshot(reader)
        assert pinned == s1
        before = list_documents(reader, pinned)
        assert before == [SnapshotDocument(doc_version_id=doc1, parse_revision_id=rev1)]

        # Another connection publishes S2 = S1 + a second document, with a re-parse of doc1.
        with connect(fresh_db) as writer:
            config = one(
                writer, "SELECT chunking_config_id FROM snapshot WHERE snapshot_id = %s", (s1,)
            )
            doc2 = insert_document(writer, url="https://www.nitt.edu/b")
            rev2 = insert_parse_revision(writer, doc2.doc_version_id)
            rev1b = insert_parse_revision(writer, doc1, parser_version="2")
            embedding = one(
                writer,
                "SELECT embedding_config_id FROM snapshot_embedding_config WHERE snapshot_id = %s",
                (s1,),
            )
            s2 = create_staging_snapshot(
                writer, chunking_config_id=config, parent_id=s1, embedding_config_id=embedding
            )
            add_member(writer, s2, doc1, rev1b)
            add_member(writer, s2, doc2.doc_version_id, rev2)
            publish(writer, s2)
            writer.commit()

        # The pinned request still sees exactly S1.
        assert list_documents(reader, pinned) == before
        assert get_snapshot(reader, pinned).state is SnapshotState.PUBLISHED
        # A new request pins S2, which selects the newer parse of doc1 (historical raw kept).
        assert pin_current_snapshot(reader) == s2
        assert {d.parse_revision_id for d in list_documents(reader, SnapshotId(s2))} == {
            rev1b,
            rev2,
        }


# --- API shape ---------------------------------------------------------------------


def test_snapshot_reads_take_snapshot_id_explicitly() -> None:
    """Every read in core.snapshot except pinning takes `snapshot_id: SnapshotId` (I2)."""
    functions = [
        f
        for name, f in inspect.getmembers(snapshot_module, inspect.isfunction)
        if f.__module__ == snapshot_module.__name__ and not name.startswith("_")
    ]
    assert functions
    for f in functions:
        if f is pin_current_snapshot:
            continue
        params = inspect.signature(f, eval_str=True).parameters
        assert "snapshot_id" in params, f.__name__
        assert params["snapshot_id"].annotation is SnapshotId, f.__name__


def test_unknown_snapshot_is_an_error_not_an_empty_result(db: Conn) -> None:
    with pytest.raises(SnapshotNotFoundError):
        list_documents(db, SnapshotId(999_999_999))
