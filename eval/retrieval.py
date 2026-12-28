"""Development retrieval comparison: lexical vs dense vs hybrid vs hybrid+rerank.

    python -m eval.retrieval --queries eval/drafts/retrieval-dev-a6-v1.jsonl \
        --snapshot-label LABEL --out eval/reports/<name>

Queries are development drafts (``provenance: unvalidated_draft``) with document-level relevance
judged with an AI coding assistant from the parsed text; they are NOT gold, are not
manually verified and never enter eval/bench/. The development documents were also used to
write the queries, so these are development-set results, not held-out results.

Metrics are document-level (a returned chunk counts for the document it came from), at
cut-offs 5, 10 and 20:

* ``hit@k``: at least one relevant document in the top k;
* ``recall@k``: mean fraction of a query's relevant documents in the top k;
* ``all@k`` (complete evidence set): every listed relevant document in the top k. Reported
  only over queries with more than one relevant document. The annotations do not say
  whether several documents are alternatives or all required, so this is a strict bound;
* ``mrr``: reciprocal rank of the first relevant document within the top 20.

Modes: ``lexical`` (fts + identifier), ``dense``, ``hybrid`` (all three, RRF),
``hybrid_rerank`` (hybrid, then the configured cross-encoder over the top ``rerank.pool``
fused candidates; ``--no-rerank`` skips it) and ``identifier`` alone, which runs only on
queries where identifiers were extracted.
Absent-evidence queries have no relevant document; the report gives what each mode returned
and its top dense cosine, because retrieval always ranks something and abstention is decided
downstream. Their absence was checked against the 93 development documents only, not
against the frozen corpus or the website. Retrieval results say nothing about answer
accuracy.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from config.answer import AnswerSettings
from config.ingest import IngestSettings
from contracts.evidence import OperatorResult
from contracts.ids import SnapshotId
from core.identifiers import IDENTIFIER_VERSION, extract_identifiers
from core.operators.search_text import Channel, SearchParams, search_text
from db.connection import connect
from workers.inference import DenseEmbedder, build_reranker

MODES: dict[str, tuple[Channel, ...]] = {
    "lexical": ("fts", "identifier"),
    "dense": ("dense",),
    "hybrid": ("fts", "identifier", "dense"),
    "hybrid_rerank": ("fts", "identifier", "dense"),
    "identifier": ("identifier",),
}
CUTOFFS = (5, 10, 20)
K = max(CUTOFFS)


def _doc_ranks(result: OperatorResult, relevant: list[str]) -> dict[str, int]:
    """Relevant sha prefix -> 1-based rank of its first returned chunk."""
    out: dict[str, int] = {}
    for rank, item in enumerate(result.items, 1):
        for r in relevant:
            if r not in out and item.citation.raw_sha256.startswith(r):
                out[r] = rank
    return out


def _summary(rows: list[dict[str, Any]], mode: str) -> dict[str, float | int]:
    runs = [r[mode] for r in rows if mode in r]
    n = len(runs)
    if not n:
        return {"n": 0}
    out: dict[str, float | int] = {"n": n}
    for k in CUTOFFS:
        out[f"hit@{k}"] = round(
            sum(x["first"] is not None and x["first"] <= k for x in runs) / n, 3
        )
        out[f"recall@{k}"] = round(
            sum(sum(v <= k for v in x["doc_ranks"].values()) / x["n_relevant"] for x in runs) / n,
            3,
        )
    multi = [x for x in runs if x["n_relevant"] > 1]
    if multi:
        out["multi_n"] = len(multi)
        for k in CUTOFFS:
            out[f"all@{k}"] = round(
                sum(
                    len(x["doc_ranks"]) == x["n_relevant"] and max(x["doc_ranks"].values()) <= k
                    for x in multi
                )
                / len(multi),
                3,
            )
    out["mrr"] = round(sum(1 / x["first"] for x in runs if x["first"] is not None) / n, 3)
    return out


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def _configs(conn: Any, snapshot: SnapshotId) -> dict[str, Any]:
    row = conn.execute(
        "SELECT s.chunking_config_id, cc.chunker_version, cc.params,"
        " se.embedding_config_id, ec.config_hash"
        " FROM snapshot s"
        " JOIN chunking_config cc USING (chunking_config_id)"
        " JOIN snapshot_embedding_config se USING (snapshot_id)"
        " JOIN embedding_config ec USING (embedding_config_id)"
        " WHERE s.snapshot_id = %s",
        (snapshot,),
    ).fetchone()
    parsers = conn.execute(
        "SELECT p.parser, p.parser_version, p.config_hash, count(*)"
        " FROM snapshot_parse_revision m JOIN parse_revision p USING (parse_revision_id)"
        " WHERE m.snapshot_id = %s GROUP BY 1, 2, 3",
        (snapshot,),
    ).fetchall()
    return {
        "chunking_config_id": row[0],
        "chunker_version": row[1],
        "chunker_params": row[2],
        "embedding_config_id": row[3],
        "embedding_config_hash": row[4],
        "parse_revisions": [
            {"parser": p[0], "parser_version": p[1], "config_hash": p[2], "members": p[3]}
            for p in parsers
        ],
        "identifier_version": IDENTIFIER_VERSION,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--snapshot-label", required=True)
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--no-rerank", action="store_true", help="skip the hybrid_rerank mode")
    args = ap.parse_args(argv)
    queries = [json.loads(ln) for ln in Path(args.queries).read_text().splitlines() if ln.strip()]
    assert all(q["provenance"] == "unvalidated_draft" and q["use"] == "dev_only" for q in queries)
    emb = IngestSettings().embedding
    encoder = DenseEmbedder(emb.spec(), device=emb.device, batch_size=1)
    encoder.encode_query("warm-up")  # first-call cost is excluded from the latency figures
    rerank_cfg = AnswerSettings().rerank
    modes = {m: ch for m, ch in MODES.items() if not (args.no_rerank and m == "hybrid_rerank")}
    reranker = None
    if "hybrid_rerank" in modes:
        reranker = build_reranker(rerank_cfg)
        reranker.score("warm-up", ["warm-up"])
    params_by_mode = {
        m: SearchParams(
            k=K,
            channels=ch,
            rerank_pool=rerank_cfg.pool,
            rerank_passage_chars=rerank_cfg.passage_chars,
        )
        for m, ch in modes.items()
    }
    rows: list[dict[str, Any]] = []
    with connect(role="app") as conn:
        found = conn.execute(
            "SELECT snapshot_id FROM snapshot WHERE label = %s AND state = 'published'"
            " ORDER BY snapshot_id DESC LIMIT 1",
            (args.snapshot_label,),
        ).fetchone()
        if found is None:
            raise SystemExit(f"no published snapshot labelled {args.snapshot_label!r}")
        snapshot = SnapshotId(int(found[0]))
        configs = _configs(conn, snapshot)
        for q in queries:
            ids = extract_identifiers(q["query"])
            row: dict[str, Any] = {k: q[k] for k in ("query_id", "category", "query")}
            row["relevant"] = q["relevant"]
            row["query_identifiers"] = ids
            for mode, params in params_by_mode.items():
                if mode == "identifier" and not ids:
                    continue
                result = search_text(
                    conn,
                    snapshot,
                    q["query"],
                    encoder=encoder,
                    params=params,
                    reranker=reranker if mode == "hybrid_rerank" else None,
                )
                if result.error or "rerank_error" in result.diagnostics:
                    raise SystemExit(f"{q['query_id']} {mode}: {result.error}")
                if any(item.snapshot_id != snapshot for item in result.items):
                    raise SystemExit(f"{q['query_id']} {mode}: item outside the pinned snapshot")
                ranks = _doc_ranks(result, q["relevant"])
                top = result.items[0] if result.items else None
                dense = (
                    next((s.score for s in top.scores if s.channel == "dense"), None)
                    if top
                    else None
                )
                row[mode] = {
                    "status": result.status.value,
                    "n_relevant": len(q["relevant"]),
                    "doc_ranks": ranks,
                    "first": min(ranks.values()) if ranks else None,
                    "top": [
                        {
                            "url": it.citation.canonical_url,
                            "sha": it.citation.raw_sha256[:10],
                            "header": it.header[:120],
                        }
                        for it in result.items[:3]
                    ],
                    "top_dense_cosine": dense,
                    "diagnostics": dict(result.diagnostics),
                }
            rows.append(row)
        conn.rollback()

    answerable = [r for r in rows if r["category"] != "absent"]
    latency: dict[str, dict[str, float | None]] = {}
    for mode in modes:
        diags = [r[mode]["diagnostics"] for r in rows if mode in r]
        latency[mode] = {
            key: _median([float(d[key]) for d in diags if key in d])
            for key in ("encode_ms", "fts_ms", "dense_ms", "rerank_ms", "total_ms")
        }
    cats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable:
        cats[r["category"]].append(r)
    absent = [r for r in rows if r["category"] == "absent"]
    top_dense = [
        r["dense"]["top_dense_cosine"] for r in answerable if r["dense"]["top_dense_cosine"]
    ]
    absent_dense = [
        r["dense"]["top_dense_cosine"] for r in absent if r["dense"]["top_dense_cosine"]
    ]
    report: dict[str, Any] = {
        "snapshot_id": snapshot,
        "snapshot_label": args.snapshot_label,
        "queries_file": args.queries,
        "n_queries": len(rows),
        "n_answerable": len(answerable),
        "n_with_identifiers": sum(bool(r["query_identifiers"]) for r in rows),
        "configs": configs,
        "embedding": emb.spec().model_dump(),
        "embedding_device": encoder.device,
        "search_params": {"k": K, "channel_depth": SearchParams().channel_depth, "rrf_k": 60},
        "reranker": (
            {**rerank_cfg.model_dump(), "loaded": reranker.name} if reranker is not None else None
        ),
        "provenance": (
            "unvalidated_draft development queries and relevance; not gold; not human-verified;"
            " development-set results, not held-out; not answer accuracy"
        ),
        "overall": {m: _summary(answerable, m) for m in modes},
        "by_category": {c: {m: _summary(rs, m) for m in modes} for c, rs in sorted(cats.items())},
        "latency_ms_median": latency,
        "dense_top_cosine_median": {
            "answerable": _median(top_dense) if top_dense else None,
            "absent": _median(absent_dense) if absent_dense else None,
        },
        "absent_scope": "absence checked against the 93 development documents only",
        "absent": [
            {
                "query_id": r["query_id"],
                "query": r["query"],
                **{
                    m: {k: r[m][k] for k in ("status", "top", "top_dense_cosine")}
                    for m in ("lexical", "dense", "hybrid", "hybrid_rerank")
                    if m in r
                },
            }
            for r in absent
        ],
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("overall", "latency_ms_median")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
