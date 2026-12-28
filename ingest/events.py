"""Append-only processing outcomes (``ingest_event``)."""

from __future__ import annotations

from typing import Any, Literal

import psycopg
from psycopg.types.json import Jsonb

Stage = Literal["load", "parse", "chunk", "embed", "snapshot"]
Outcome = Literal["created", "reused", "quarantined", "failed", "skipped"]


def record_event(
    conn: psycopg.Connection[Any],
    run_label: str,
    stage: Stage,
    outcome: Outcome,
    *,
    raw_sha256: str | None = None,
    doc_version_id: int | None = None,
    parse_revision_id: int | None = None,
    config_hash: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO ingest_event (run_label, stage, outcome, raw_sha256, doc_version_id,"
        " parse_revision_id, config_hash, detail) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (
            run_label,
            stage,
            outcome,
            raw_sha256,
            doc_version_id,
            parse_revision_id,
            config_hash,
            Jsonb(detail or {}),
        ),
    )
