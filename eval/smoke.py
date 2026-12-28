"""Functional smoke tests of the answer path on the current development snapshot.

    uv run python -m eval.smoke --out eval/reports/<date>-smoke-v1

Each item names the execution path it must take (``expect_routes``) and optional checks
(first source names a year; an identifier is redacted). For every answer it also checks
citation provenance against the database: each cited evidence id is a chunk of the pinned
snapshot's representation, and each source URL and hash are the ones recorded for that
document version.

These are smoke tests that show the paths execute; they were drafted with an AI coding
assistant, are not gold and measure no answer accuracy. The report records the full answers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from config.answer import AnswerSettings
from config.ingest import IngestSettings
from config.llm import get_llm_settings
from contracts.answer import Answer
from core.planner.engine import EngineDeps, answer_question
from core.representation import get_representation, snapshot_chunk_ids
from core.snapshot import get_snapshot, pin_current_snapshot
from db.connection import connect
from workers.inference import DenseEmbedder, build_reranker


def _provenance(conn: Any, allowed: set[str], answer: Answer) -> list[str]:
    problems = []
    markers = {s.marker for s in answer.sources}
    for section in answer.sections:
        if not set(section.cites) <= markers:
            problems.append(f"section cites unknown marker {section.cites}")
    for src in answer.sources:
        if not set(src.evidence_ids) <= allowed:
            problems.append(f"source {src.marker} cites evidence outside the snapshot")
        row = conn.execute(
            "SELECT s.canonical_url, dv.raw_sha256 FROM document_version dv"
            " JOIN source s ON s.source_id = dv.source_id WHERE dv.doc_version_id = %s",
            (src.doc_version_id,),
        ).fetchone()
        if row is None or (row[0], row[1]) != (src.url, src.raw_sha256):
            problems.append(f"source {src.marker} URL/hash differ from the document record")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.smoke")
    ap.add_argument("--items", default="eval/smoke/smoke-v1.jsonl")
    ap.add_argument("--out", required=True, help="report path without extension")
    ap.add_argument(
        "--prose", action="store_true", help="use the configured Groq prose model (live calls)"
    )
    ap.add_argument(
        "--planner",
        action="store_true",
        help="use the configured Groq query-contract model for complex questions (live calls)",
    )
    ap.add_argument(
        "--pause", type=float, default=0.0, help="seconds between items (provider rate limits)"
    )
    args = ap.parse_args(argv)
    items = [json.loads(ln) for ln in Path(args.items).read_text().splitlines() if ln.strip()]
    emb = IngestSettings().embedding
    settings = AnswerSettings()
    encoder = DenseEmbedder(
        emb.spec(),
        device=settings.query_encoder_device,
        batch_size=1,
        half_precision=settings.query_encoder_half_precision,
    )
    encoder.encode_query("warm-up")
    prose = None
    checker = None
    if args.prose:
        from workers.inference import build_nli_checker
        from workers.llm import GroqProse

        prose = GroqProse()
        checker = build_nli_checker(settings.nli)
    reranker = build_reranker(settings.rerank) if settings.rerank.enabled else None
    planner = None
    if args.planner:
        from workers.llm import GroqStructured

        planner = GroqStructured()
    deps = EngineDeps(
        encoder=encoder,
        prose=prose,
        settings=settings,
        budget=get_llm_settings().budget,
        checker=checker,
        reranker=reranker,
        planner=planner,
    )
    results = []
    with connect(role="app") as conn:
        conn.read_only = True
        snapshot = pin_current_snapshot(conn)
        meta = get_snapshot(conn, snapshot)
        allowed = {
            f"chunk:{c}" for c in snapshot_chunk_ids(conn, get_representation(conn, snapshot))
        }
        for n, item in enumerate(items):
            if n and args.pause:
                time.sleep(args.pause)
            answer = answer_question(conn, snapshot, item["question"], deps)
            checks: dict[str, bool] = {
                "route": answer.route.value in item["expect_routes"],
            }
            problems = _provenance(conn, allowed, answer)
            checks["citation_provenance"] = not problems
            if "expect_first_source_year" in item:
                first = answer.sources[0].years_mentioned if answer.sources else ()
                checks["temporal_order"] = item["expect_first_source_year"] in first
            if "expect_redacted" in item:
                checks["redacted"] = item["expect_redacted"] not in json.dumps(
                    answer.model_dump(mode="json")
                )
            results.append(
                {
                    "id": item["id"],
                    "kind": item["kind"],
                    "question": item["question"],
                    "passed": all(checks.values()),
                    "checks": checks,
                    "problems": problems,
                    "answer": answer.model_dump(mode="json"),
                }
            )
        conn.rollback()
    report = {
        "snapshot_id": snapshot,
        "snapshot_label": meta.label,
        "items_file": args.items,
        "prose_model": prose.model_id if prose else "not used: text path is extractive",
        "claim_checker": checker.version if checker else None,
        "reranker": reranker.name if reranker else None,
        "planner_model": planner.model_id if planner else None,
        "provenance": "unvalidated_draft smoke items; not gold; no accuracy is measured",
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "results": results,
    }
    out = Path(args.out).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    for r in results:
        print(
            f"{'PASS' if r['passed'] else 'FAIL'} {r['id']} {r['kind']:22}"
            f" route={r['answer']['route']:22} prose={r['answer']['trace'].get('prose')}"
            f" calls={r['answer']['trace'].get('llm_calls')} {r['checks']}"
        )
    print(f"{report['passed']}/{report['total']} passed; report {out}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
