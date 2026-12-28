"""``get_link``: documents in the pinned snapshot that match a navigational purpose (I2, I8,
I12).

There is no curated ``link`` table yet (curated external portals are an open
decision). This first version matches the purpose against the titles and URL paths of documents
the snapshot holds, so every returned link is a NITT URL that was fetched, hashed and
parsed: a verified *source* link, not a claim about which portal serves a purpose. The
URL comes from the ``source`` row, never from model output (I8).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit

import psycopg

from contracts.evidence import ChannelScore, OperatorResult, OperatorStatus
from contracts.ids import SnapshotId
from core.operators.search_text import hydrate
from core.representation import RepresentationMissingError, get_representation
from core.verify import content_terms

OPERATOR = "get_link"

_DOCS = (
    "SELECT DISTINCT ON (spr.doc_version_id) spr.doc_version_id, c.chunk_id,"
    " src.canonical_url, p.diagnostics->>'title'"
    " FROM snapshot_parse_revision spr"
    " JOIN parse_revision p ON p.parse_revision_id = spr.parse_revision_id"
    " JOIN document_version dv ON dv.doc_version_id = spr.doc_version_id"
    " JOIN source src ON src.source_id = dv.source_id"
    " JOIN chunk c ON c.parse_revision_id = spr.parse_revision_id"
    "  AND c.chunking_config_id = %(chunking_config_id)s"
    " WHERE spr.snapshot_id = %(snapshot_id)s"
    " ORDER BY spr.doc_version_id, c.chunk_id"
)
_SEPARATORS = re.compile(r"[/_.\-+%=?&]+")


@dataclass(frozen=True)
class LinkParams:
    k: int = 3
    min_score: float = 0.6  # fraction of the purpose's content terms found in title + path


def _path_text(url: str) -> str:
    parts = urlsplit(url)
    return _SEPARATORS.sub(" ", unquote(parts.path)).replace("www", " ")


def get_link(
    conn: psycopg.Connection[Any],
    snapshot_id: SnapshotId,
    purpose: str,
    params: LinkParams | None = None,
) -> OperatorResult:
    params = params or LinkParams()
    wanted = content_terms(purpose)
    if not wanted:
        return OperatorResult(
            operator=OPERATOR, snapshot_id=snapshot_id, status=OperatorStatus.NOT_FOUND
        )
    try:
        rep = get_representation(conn, snapshot_id)
        rows = conn.execute(
            _DOCS, {"snapshot_id": snapshot_id, "chunking_config_id": rep.chunking_config_id}
        ).fetchall()
        scored: list[tuple[float, int, str]] = []
        for _doc, chunk_id, url, title in rows:
            have = content_terms(f"{title or ''} {_path_text(url)}")
            score = len(wanted & have) / len(wanted)
            if score >= params.min_score:
                scored.append((score, int(chunk_id), url))
        # higher score first; then web pages before files, shorter URLs first; then id
        scored.sort(key=lambda s: (-s[0], s[2].lower().endswith(".pdf"), len(s[2]), s[1]))
        fused: list[tuple[int, float, list[ChannelScore]]] = [
            (chunk_id, score, []) for score, chunk_id, _ in scored[: params.k]
        ]
        items = hydrate(conn, snapshot_id, fused, final_channel="link")
    except (RepresentationMissingError, psycopg.Error) as exc:
        return OperatorResult(
            operator=OPERATOR,
            snapshot_id=snapshot_id,
            status=OperatorStatus.ERROR,
            error=f"{type(exc).__name__}: {exc}",
        )
    return OperatorResult(
        operator=OPERATOR,
        snapshot_id=snapshot_id,
        status=OperatorStatus.OK if items else OperatorStatus.NOT_FOUND,
        items=tuple(items),
        diagnostics={"documents_scanned": len(rows), "purpose_terms": len(wanted)},
    )
