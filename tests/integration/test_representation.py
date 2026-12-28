"""Representation isolation: one chunking config and one embedding config per
snapshot; chunks and vectors of other representations never appear in its retrieval scope."""

from __future__ import annotations

import pytest
from psycopg import errors

from contracts.ids import SnapshotId
from contracts.representation import EmbeddingSpec
from core.representation import (
    RepresentationMissingError,
    get_representation,
    snapshot_chunk_ids,
    snapshot_embedded_chunk_ids,
)
from core.snapshot import pin_current_snapshot
from tests.factories import (
    Conn,
    add_member,
    create_staging_snapshot,
    insert_block,
    insert_chunk,
    insert_chunking_config,
    insert_document,
    insert_embedding_config,
    insert_parse_revision,
)

pytestmark = pytest.mark.db


def _embed(db: Conn, chunk_id: int, config_id: int, vector: str = "[1,0,0]") -> None:
    db.execute(
        "INSERT INTO chunk_embedding (chunk_id, embedding_config_id, embedding)"
        " VALUES (%s, %s, %s::vector)",
        (chunk_id, config_id, vector),
    )


def test_retrieval_scope_never_mixes_representations(db: Conn) -> None:
    doc = insert_document(db)
    old_rev = insert_parse_revision(db, doc.doc_version_id, parser_version="1")
    new_rev = insert_parse_revision(db, doc.doc_version_id, parser_version="2")
    chunker_a, chunker_b = insert_chunking_config(db, "a"), insert_chunking_config(db, "b")
    embed_x = insert_embedding_config(db, "x")
    embed_y = insert_embedding_config(db, "y")
    chunks = {}
    for rev in (old_rev, new_rev):
        block = insert_block(db, rev, 0)
        for chunker in (chunker_a, chunker_b):
            chunk = insert_chunk(db, rev, chunker, [block])
            chunks[(rev, chunker)] = chunk
            _embed(db, chunk, embed_x)
            _embed(db, chunk, embed_y)
    snap = create_staging_snapshot(db, chunking_config_id=chunker_b, embedding_config_id=embed_y)
    add_member(db, snap, doc.doc_version_id, new_rev)

    rep = get_representation(db, SnapshotId(snap))
    assert (rep.chunking_config_id, rep.embedding_config_id) == (chunker_b, embed_y)
    assert snapshot_chunk_ids(db, rep) == [chunks[(new_rev, chunker_b)]]
    assert snapshot_embedded_chunk_ids(db, rep) == [chunks[(new_rev, chunker_b)]]


def test_bootstrap_snapshot_has_no_representation(db: Conn) -> None:
    with pytest.raises(RepresentationMissingError):
        get_representation(db, pin_current_snapshot(db))


def test_one_embedding_config_per_snapshot(db: Conn) -> None:
    snap = create_staging_snapshot(db, embedding_config_id=insert_embedding_config(db, "x"))
    with pytest.raises(errors.UniqueViolation):
        db.execute(
            "INSERT INTO snapshot_embedding_config VALUES (%s, %s)",
            (snap, insert_embedding_config(db, "y")),
        )


def test_vector_dimensions_must_match_the_config(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    chunk = insert_chunk(db, rev, insert_chunking_config(db), [insert_block(db, rev, 0)])
    with pytest.raises(errors.RaiseException, match="expects 3"):
        _embed(db, chunk, insert_embedding_config(db, dims=3), "[1,0]")


def test_fts_columns_are_generated_from_header_and_body(db: Conn) -> None:
    doc = insert_document(db)
    rev = insert_parse_revision(db, doc.doc_version_id)
    chunk = insert_chunk(db, rev, insert_chunking_config(db), [insert_block(db, rev, 0)])
    row = db.execute(
        "SELECT fts_simple @@ to_tsquery('simple', 'header & body'),"
        " fts_english @@ plainto_tsquery('english', 'bodies') FROM chunk WHERE chunk_id = %s",
        (chunk,),
    ).fetchone()
    assert row == (True, True)


def test_embedding_spec_hash_changes_with_any_vector_affecting_field() -> None:
    base = EmbeddingSpec(
        model_id="BAAI/bge-m3",
        model_revision="abc",
        dims=1024,
        normalized=True,
        max_input_tokens=1024,
        input_template="header_det\n\nbody",
    )
    assert base.config_hash() == base.model_copy().config_hash()
    for change in (
        {"model_revision": "def"},
        {"max_input_tokens": 512},
        {"input_template": "body"},
        {"params": {"pooling": "cls"}},
    ):
        assert base.model_copy(update=change).config_hash() != base.config_hash(), change
