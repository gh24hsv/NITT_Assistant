"""Persist parse revisions and their blocks (I1).

A parse revision is written in one transaction with all its blocks and dependencies, so an
interrupted run leaves either a complete revision or none. Identity is
``(doc_version_id, parser, parser_version, config_hash)``: an existing revision is reused,
never edited; a changed parser or configuration produces a new revision.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from contracts.parse import ParsedDocument


def find_parse_revision(
    conn: psycopg.Connection[Any],
    doc_version_id: int,
    parser: str,
    parser_version: str,
    config_hash: str,
) -> tuple[int, str] | None:
    row = conn.execute(
        "SELECT parse_revision_id, quality FROM parse_revision WHERE doc_version_id = %s"
        " AND parser = %s AND parser_version = %s AND config_hash = %s",
        (doc_version_id, parser, parser_version, config_hash),
    ).fetchone()
    return None if row is None else (int(row[0]), str(row[1]))


def insert_parse_revision(
    conn: psycopg.Connection[Any],
    doc_version_id: int,
    parser: str,
    parser_version: str,
    config_hash: str,
    parsed: ParsedDocument,
) -> int:
    """Insert the revision, blocks and dependencies. Call inside a transaction."""
    diagnostics = {
        **parsed.diagnostics,
        "title": parsed.title,
        "media_type": parsed.media_type,
        "quality_reasons": list(parsed.quality_reasons),
    }
    row = conn.execute(
        "INSERT INTO parse_revision (doc_version_id, parser, parser_version, config_hash,"
        " norm_hash, quality, diagnostics) VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " RETURNING parse_revision_id",
        (
            doc_version_id,
            parser,
            parser_version,
            config_hash,
            parsed.norm_hash(),
            parsed.quality,
            Jsonb(diagnostics),
        ),
    ).fetchone()
    assert row is not None
    revision = int(row[0])
    ids: dict[int, int] = {}
    spans = parsed.offsets()
    with conn.cursor() as cur:
        for block, (start, end) in zip(parsed.blocks, spans, strict=True):
            cur.execute(
                "INSERT INTO block (parse_revision_id, ord, type, level, text, page, bbox,"
                " char_start, char_end, block_hash, parent_block_id, attrs)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING block_id",
                (
                    revision,
                    block.ord,
                    block.type.value,
                    block.level,
                    block.text,
                    block.page,
                    list(block.bbox) if block.bbox else None,
                    start,
                    end,
                    block.block_hash(),
                    ids[block.parent_ord] if block.parent_ord is not None else None,
                    Jsonb(block.attrs),
                ),
            )
            fetched = cur.fetchone()
            assert fetched is not None
            ids[block.ord] = int(fetched[0])
        for dep in parsed.dependencies:
            cur.execute(
                "INSERT INTO block_dependency (block_id, depends_on_block_id, parse_revision_id,"
                " kind) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (ids[dep.block_ord], ids[dep.depends_on_ord], revision, dep.kind),
            )
    return revision
