"""``search_text``: snapshot-scoped hybrid text retrieval (I2, I5, I11).

Three channels over the pinned snapshot's representation (``core.representation``):

* ``fts``: PostgreSQL full-text search over the ``simple`` and ``english`` columns with an
  OR query of the question's non-stopword lexemes, ranked by ``ts_rank_cd`` (this is not
  BM25);
* ``identifier``: exact overlap of normalised identifiers (``core.identifiers``);
* ``dense``: exact cosine distance over the snapshot's embedding config (no ANN index).

Results are fused with reciprocal rank fusion (k = 60). When a ``PassageReranker`` is
given, the top ``rerank_pool`` fused candidates are re-scored by a cross-encoder and
reordered. Reranking only reorders that pool: it never adds an
item, so eligibility and provenance are exactly those of the fused candidates. If the
reranker fails, the fused order is kept and the failure is recorded in the diagnostics.
Dependency units are kept whole by the chunker, so a returned chunk already
carries its step list, condition or table footnotes.

Applicability metadata does not exist yet, so every item is ``unknown``
with the unresolved condition ``validity_metadata_not_extracted``: retrieval-eligible,
never presented as verified-current. An empty result is ``not_found`` (nothing found in
what is indexed), distinct from ``error``.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import psycopg

from contracts.evidence import (
    AnswerState,
    ChannelScore,
    Citation,
    EvidenceItem,
    OperatorResult,
    OperatorStatus,
)
from contracts.ids import ChunkId, DocVersionId, ParseRevisionId, SnapshotId
from contracts.representation import RetrievalRepresentation
from core.identifiers import extract_identifiers
from core.representation import SNAPSHOT_CHUNKS, RepresentationMissingError, get_representation

OPERATOR = "search_text"
UNRESOLVED = ("validity_metadata_not_extracted",)
Channel = Literal["fts", "identifier", "dense"]


class QueryEncoder(Protocol):
    config_hash: str

    def encode_query(self, query: str) -> list[float]: ...


class PassageReranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class SearchParams:
    k: int = 8
    channel_depth: int = 50  # candidates per channel entering fusion
    rrf_k: int = 60
    channels: tuple[Channel, ...] = ("fts", "identifier", "dense")
    rerank_pool: int = 30  # fused candidates the reranker re-scores (used only with a reranker)
    rerank_passage_chars: int = 1500


_QUERY_CTE = (
    "WITH q AS (SELECT"
    " coalesce((SELECT string_agg(quote_literal(lexeme), ' | ')"
    "  FROM unnest(to_tsvector('english', %(q)s))), '')::tsquery AS qe,"
    " coalesce((SELECT string_agg(quote_literal(s.lexeme), ' | ')"
    "  FROM unnest(to_tsvector('simple', %(q)s)) s"
    "  WHERE to_tsvector('english', s.lexeme) <> ''::tsvector), '')::tsquery AS qs)"
)

_FTS = (
    _QUERY_CTE + " SELECT c.chunk_id,"  # noqa: S608 - module constants only
    " ts_rank_cd(c.fts_english, q.qe, 1) + ts_rank_cd(c.fts_simple, q.qs, 1) AS score"
    f" FROM ({SNAPSHOT_CHUNKS}) s JOIN chunk c ON c.chunk_id = s.chunk_id CROSS JOIN q"
    " WHERE c.fts_english @@ q.qe OR c.fts_simple @@ q.qs"
    " ORDER BY score DESC, c.chunk_id LIMIT %(depth)s"
)

_IDENTIFIER = (
    _QUERY_CTE + " SELECT c.chunk_id,"  # noqa: S608 - module constants only
    " cardinality(ARRAY(SELECT unnest(c.identifiers) INTERSECT SELECT unnest(%(ids)s::text[])))"
    "  + ts_rank_cd(c.fts_simple, q.qs, 1) AS score"
    f" FROM ({SNAPSHOT_CHUNKS}) s JOIN chunk c ON c.chunk_id = s.chunk_id CROSS JOIN q"
    " WHERE c.identifiers && %(ids)s::text[]"
    " ORDER BY score DESC, c.chunk_id LIMIT %(depth)s"
)

_DENSE = (
    "SELECT s.chunk_id, 1 - (e.embedding <=> %(vec)s::vector) AS score"  # noqa: S608
    f" FROM ({SNAPSHOT_CHUNKS}) s JOIN chunk_embedding e ON e.chunk_id = s.chunk_id"
    "  AND e.embedding_config_id = %(embedding_config_id)s"
    " ORDER BY e.embedding <=> %(vec)s::vector, s.chunk_id LIMIT %(depth)s"
)

_HYDRATE = (
    "SELECT c.chunk_id, c.parse_revision_id, c.header_det, c.body, p.doc_version_id,"
    " src.canonical_url, dv.raw_sha256, dv.first_observed_at, p.diagnostics->>'title',"
    " (SELECT array_agg(cb.block_id ORDER BY cb.ord) FROM chunk_block cb"
    "   WHERE cb.chunk_id = c.chunk_id),"
    " (SELECT min(b.page) FROM chunk_block cb JOIN block b ON b.block_id = cb.block_id"
    "   WHERE cb.chunk_id = c.chunk_id),"
    " (SELECT max(b.page) FROM chunk_block cb JOIN block b ON b.block_id = cb.block_id"
    "   WHERE cb.chunk_id = c.chunk_id)"
    " FROM chunk c JOIN parse_revision p ON p.parse_revision_id = c.parse_revision_id"
    " JOIN document_version dv ON dv.doc_version_id = p.doc_version_id"
    " JOIN source src ON src.source_id = dv.source_id"
    " WHERE c.chunk_id = ANY(%(ids)s)"
)


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


def _check_encoder(
    conn: psycopg.Connection[Any], rep: RetrievalRepresentation, encoder: QueryEncoder
) -> None:
    row = conn.execute(
        "SELECT config_hash FROM embedding_config WHERE embedding_config_id = %s",
        (rep.embedding_config_id,),
    ).fetchone()
    if row is None or row[0] != encoder.config_hash:
        raise ValueError("query encoder does not match the snapshot's embedding config")


def _channel(
    conn: psycopg.Connection[Any], sql: str, params: dict[str, Any]
) -> list[tuple[int, float]]:
    return [(int(r[0]), float(r[1])) for r in conn.execute(sql, params).fetchall()]


def rrf(
    ranked: dict[str, list[tuple[int, float]]], rrf_k: int
) -> list[tuple[int, float, list[ChannelScore]]]:
    """Reciprocal rank fusion. Ties are broken by chunk id, so results are deterministic."""
    fused: dict[int, float] = defaultdict(float)
    scores: dict[int, list[ChannelScore]] = defaultdict(list)
    for channel, hits in ranked.items():
        for rank, (chunk_id, score) in enumerate(hits, 1):
            fused[chunk_id] += 1.0 / (rrf_k + rank)
            scores[chunk_id].append(ChannelScore(channel=channel, rank=rank, score=score))
    order = sorted(fused, key=lambda c: (-fused[c], c))
    return [(c, fused[c], scores[c]) for c in order]


def search_text(
    conn: psycopg.Connection[Any],
    snapshot_id: SnapshotId,
    query: str,
    *,
    encoder: QueryEncoder | None = None,
    params: SearchParams | None = None,
    reranker: PassageReranker | None = None,
) -> OperatorResult:
    params = params or SearchParams()
    started = time.perf_counter()
    diagnostics: dict[str, float | int | str] = {}
    try:
        rep = get_representation(conn, snapshot_id)
        base = {
            "snapshot_id": rep.snapshot_id,
            "chunking_config_id": rep.chunking_config_id,
            "depth": params.channel_depth,
            "q": query,
        }
        ranked: dict[str, list[tuple[int, float]]] = {}
        if "fts" in params.channels:
            t = time.perf_counter()
            ranked["fts"] = _channel(conn, _FTS, base)
            diagnostics["fts_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if "identifier" in params.channels:
            ids = extract_identifiers(query)
            diagnostics["query_identifiers"] = ",".join(ids)
            if ids:
                ranked["identifier"] = _channel(conn, _IDENTIFIER, {**base, "ids": ids})
        if "dense" in params.channels:
            if encoder is None:
                raise ValueError("the dense channel needs a query encoder")
            _check_encoder(conn, rep, encoder)
            t = time.perf_counter()
            vec = _vector_literal(encoder.encode_query(query))
            diagnostics["encode_ms"] = round((time.perf_counter() - t) * 1000, 1)
            t = time.perf_counter()
            ranked["dense"] = _channel(
                conn, _DENSE, {**base, "vec": vec, "embedding_config_id": rep.embedding_config_id}
            )
            diagnostics["dense_ms"] = round((time.perf_counter() - t) * 1000, 1)
        for name, hits in ranked.items():
            diagnostics[f"{name}_candidates"] = len(hits)
        fused = rrf(ranked, params.rrf_k)
        if reranker is None:
            items = hydrate(conn, snapshot_id, fused[: params.k])
        else:
            pool = hydrate(conn, snapshot_id, fused[: max(params.rerank_pool, params.k)])
            items = rerank(query, pool, reranker, params, diagnostics)[: params.k]
    except (RepresentationMissingError, ValueError, psycopg.Error) as exc:
        return OperatorResult(
            operator=OPERATOR,
            snapshot_id=snapshot_id,
            status=OperatorStatus.ERROR,
            error=f"{type(exc).__name__}: {exc}",
            diagnostics=diagnostics,
        )
    diagnostics["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return OperatorResult(
        operator=OPERATOR,
        snapshot_id=snapshot_id,
        status=OperatorStatus.OK if items else OperatorStatus.NOT_FOUND,
        items=tuple(items),
        diagnostics=diagnostics,
    )


def hydrate(
    conn: psycopg.Connection[Any],
    snapshot_id: SnapshotId,
    fused: list[tuple[int, float, list[ChannelScore]]],
    final_channel: Literal["rrf", "link"] = "rrf",
) -> list[EvidenceItem]:
    """Build evidence items, in the given order, for chunk ids already scoped to the snapshot."""
    if not fused:
        return []
    rows = {
        int(r[0]): r for r in conn.execute(_HYDRATE, {"ids": [c for c, _, _ in fused]}).fetchall()
    }
    items = []
    for rank, (chunk_id, score, channel_scores) in enumerate(fused, 1):
        r = rows[chunk_id]
        pages = (r[10], r[11]) if r[10] is not None else (None, None)
        items.append(
            EvidenceItem(
                evidence_id=f"chunk:{chunk_id}",
                snapshot_id=snapshot_id,
                chunk_id=ChunkId(chunk_id),
                parse_revision_id=ParseRevisionId(r[1]),
                block_ids=tuple(r[9]),
                header=r[2],
                text=r[3],
                citation=Citation(
                    canonical_url=r[5],
                    raw_sha256=r[6],
                    doc_version_id=DocVersionId(r[4]),
                    title=r[8],
                    page_start=pages[0],
                    page_end=pages[1],
                    first_observed_at=r[7],
                ),
                answer_state=AnswerState.UNKNOWN,
                unresolved_conditions=UNRESOLVED,
                scores=(
                    *channel_scores,
                    ChannelScore(channel=final_channel, rank=rank, score=score),
                ),
            )
        )
    return items


def rerank(
    query: str,
    pool: list[EvidenceItem],
    reranker: PassageReranker,
    params: SearchParams,
    diagnostics: dict[str, float | int | str],
) -> list[EvidenceItem]:
    """Reorder ``pool`` by cross-encoder score; on any reranker failure keep the given order.

    The passage is the chunk header and body, clipped to ``rerank_passage_chars``. Ties keep
    the fused order, so the result is deterministic for deterministic scores.
    """
    if not pool:
        return pool
    passages = [f"{it.header}\n{it.text}"[: params.rerank_passage_chars] for it in pool]
    t = time.perf_counter()
    try:
        scores = reranker.score(query, passages)
        if len(scores) != len(pool):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(pool)} passages")
    except Exception as exc:
        diagnostics["rerank_error"] = type(exc).__name__
        diagnostics["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)
        return pool
    diagnostics["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)
    diagnostics["rerank_model"] = reranker.name
    diagnostics["rerank_pool"] = len(pool)
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
    out = []
    for rank, i in enumerate(order, 1):
        item = pool[i]
        out.append(
            item.model_copy(
                update={
                    "scores": (
                        *item.scores,
                        ChannelScore(channel="rerank", rank=rank, score=float(scores[i])),
                    )
                }
            )
        )
    return out
