"""Targeted verifier cases: NLI checker vs the lexical comparison.

    uv run python -m eval.verifier_cases --out eval/reports/<name>

Each case is (premise, claim, expected). ``expected`` is ``supported``, ``contradicted``,
``unsupported`` (neutral), ``not_supported`` (anything except supported) or
``lint_rejects`` (an exact value that the deterministic prose lint must reject before any
model sees it). Cases were drafted with an AI coding assistant to probe failure kinds; they
are not gold and the counts are not an accuracy estimate.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config.answer import NLISettings
from contracts.evidence import AnswerState, Citation, EvidenceItem
from contracts.ids import ChunkId, DocVersionId, ParseRevisionId, SnapshotId
from core.verify import LexicalSupportChecker, NLIChecker, Support, lint_prose
from workers.inference import CrossEncoder, NLIModel


def _item(text: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id="chunk:1",
        snapshot_id=SnapshotId(1),
        chunk_id=ChunkId(1),
        parse_revision_id=ParseRevisionId(1),
        block_ids=(1,),
        header="Synthetic case",
        text=text,
        citation=Citation(
            canonical_url="https://www.nitt.edu/case/",
            raw_sha256="0" * 64,
            doc_version_id=DocVersionId(1),
            first_observed_at=datetime(2026, 12, 7, tzinfo=UTC),
        ),
        answer_state=AnswerState.UNKNOWN,
        unresolved_conditions=("validity_metadata_not_extracted",),
    )


def _ok(expected: str, outcome: str) -> bool:
    if expected == "not_supported":
        return outcome not in ("supported",)
    return expected == outcome


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.verifier_cases")
    ap.add_argument("--cases", default="eval/verifier/cases-v1.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cases = [json.loads(x) for x in Path(args.cases).read_text().splitlines() if x.strip()]
    cfg = NLISettings()
    started = time.perf_counter()
    ce = CrossEncoder(cfg.model_id, cfg.model_revision, cfg.device, cfg.max_length)
    load_s = round(time.perf_counter() - started, 2)
    nli = NLIChecker(
        NLIModel(ce),
        entailment_threshold=cfg.entailment_threshold,
        contradiction_threshold=cfg.contradiction_threshold,
        window_chars=cfg.premise_window_chars,
    )
    lexical = LexicalSupportChecker()
    nli.check("warm up", [_item("warm up text")])
    rows: list[dict[str, Any]] = []
    latencies = []
    for c in cases:
        item = _item(c["premise"])
        lint = lint_prose(c["claim"])
        row: dict[str, Any] = {**c, "lint_ok": lint.ok}
        for name, checker in (("nli", nli), ("lexical", lexical)):
            if not lint.ok:
                outcome = "lint_rejects"
                detail = None
            else:
                t = time.perf_counter()
                verdict = checker.check(c["claim"], [item])
                if name == "nli":
                    latencies.append((time.perf_counter() - t) * 1000)
                outcome = (
                    "unsupported" if verdict.support is Support.UNCERTAIN else verdict.support.value
                )
                detail = verdict.detail or verdict.score
            row[name] = {"outcome": outcome, "ok": _ok(c["expected"], outcome), "detail": detail}
        rows.append(row)
    import torch

    mps = (
        round(torch.mps.driver_allocated_memory() / 2**20)
        if torch.backends.mps.is_available()
        else None
    )
    report = {
        "nli_model": ce.name,
        "nli_checker": nli.version,
        "device": ce.device,
        "load_seconds": load_s,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
        "mps_driver_allocated_mb": mps,
        "nli_latency_ms_median": round(sorted(latencies)[len(latencies) // 2], 1),
        "provenance": "unvalidated_draft probe cases; not gold; not an accuracy estimate",
        "summary": {
            name: {
                "ok": sum(r[name]["ok"] for r in rows),
                "total": len(rows),
                "false_support": sum(
                    r[name]["outcome"] == "supported" and r["expected"] != "supported" for r in rows
                ),
                "faithful_rejected": sum(
                    r["expected"] == "supported" and r[name]["outcome"] != "supported" for r in rows
                ),
            }
            for name in ("nli", "lexical")
        },
        "cases": rows,
    }
    out = Path(args.out).with_suffix(".json")
    out.write_text(json.dumps(report, indent=1, default=str))
    for r in rows:
        print(
            f"{r['id']} {r['kind']:20} exp={r['expected']:13} nli={r['nli']['outcome']:13}"
            f"{'ok ' if r['nli']['ok'] else 'BAD'} lex={r['lexical']['outcome']:12}"
            f"{'ok ' if r['lexical']['ok'] else 'BAD'} {r['nli']['detail']}"
        )
    print(json.dumps({k: report[k] for k in report if k not in ("cases",)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
