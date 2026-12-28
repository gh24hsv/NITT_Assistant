"""Planner experiment: rules-only contracts vs the semantic planner on a fixed question set.

Runs every question through the full engine twice on the pinned snapshot: once with the
deterministic contract only (no planner) and once with the configured query-contract model
(``openai/gpt-oss-20b`` by default; live calls, quota-aware pauses). Prose is off by
default so that only planning differs; ``--prose`` adds the configured prose model to the
planner condition only.

Records per question and condition: whether the planner was invoked and why, its status,
latency and tokens, the contract (goal, groups, constraints, risk), the template and plan,
group coverage, route, LLM calls and total latency. Expectations in the item file are
drafted (``unvalidated_draft``), not human-verified; the report counts agreement with them,
not accuracy.

    python -m eval.planner --out eval/reports/planner-2026-12-10 --pause 4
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
from core.planner.engine import EngineDeps, answer_question
from core.snapshot import pin_current_snapshot
from db.connection import connect
from workers.inference import DenseEmbedder, build_reranker


def _row(answer: Any) -> dict[str, Any]:
    t = answer.trace
    planner = t.get("planner", {})
    contract = t.get("contract", {})
    plan = t.get("plan", {})
    return {
        "route": answer.route.value,
        "planner_invoked": planner.get("invoked", False),
        "planner_reason": planner.get("reason"),
        "planner_status": planner.get("status") or planner.get("skipped"),
        "planner_detail": planner.get("detail"),
        "planner_ms": planner.get("ms"),
        "planner_tokens": planner.get("tokens", 0),
        "origin": contract.get("origin"),
        "goal": contract.get("goal"),
        "output_type": contract.get("output_type"),
        "risk": contract.get("risk"),
        "risk_categories": contract.get("risk_categories"),
        "constraints": sorted(
            {
                c.split(" (")[0]
                for c in [
                    *contract.get("constraints", []),
                    *(x for g in contract.get("groups", []) for x in g["constraints"]),
                ]
            }
        ),
        "groups": [{"label": g["label"], "query": g["query"]} for g in contract.get("groups", [])],
        "template": plan.get("template"),
        "executed_template": plan.get("executed_template"),
        "outcome": plan.get("outcome"),
        "operators": plan.get("operators"),
        "unsupported": plan.get("unsupported"),
        "coverage": [
            {"group": g["group"], "status": g["status"], "unconfirmed": g["unconfirmed"]}
            for g in t.get("groups", [])
        ],
        "prose": t.get("prose"),
        "search_ms": round(sum(g.get("total_ms", 0) for g in t.get("group_search", [])), 1),
        "rerank_ms": round(sum(g.get("rerank_ms", 0) for g in t.get("group_search", [])), 1),
        "llm_calls": t.get("llm_calls", 0),
        "llm_tokens": t.get("llm_tokens", 0),
        "total_ms": t.get("total_ms"),
        "sources": [s.label for s in answer.sources],
    }


def _agreement(expect: dict[str, Any], row: dict[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    if "planner" in expect:
        checks["planner"] = row["planner_invoked"] == expect["planner"]
    if "goal" in expect:
        checks["goal"] = row["goal"] == expect["goal"]
    if "groups" in expect:
        checks["groups"] = len(row["groups"]) == expect["groups"]
    if "route" in expect:
        checks["route"] = row["route"] == expect["route"]
    if "outcome" in expect:
        checks["outcome"] = row["outcome"] == expect["outcome"]
    if "template" in expect:
        checks["template"] = row["template"] == expect["template"]
    if "constraints" in expect:
        checks["constraints"] = set(expect["constraints"]) <= set(row["constraints"])
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.planner")
    ap.add_argument("--items", default="eval/planner/planner-v1.jsonl")
    ap.add_argument("--out", required=True, help="report path without extension")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds after each live call")
    ap.add_argument("--prose", action="store_true", help="prose model in the planner condition")
    args = ap.parse_args(argv)
    from workers.llm import GroqStructured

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
    reranker = build_reranker(settings.rerank) if settings.rerank.enabled else None
    llm = get_llm_settings()
    planner = GroqStructured(llm)
    prose = checker = None
    if args.prose:
        from workers.inference import build_nli_checker
        from workers.llm import GroqProse

        prose, checker = GroqProse(llm), build_nli_checker(settings.nli)
    conditions = {
        "rules": EngineDeps(
            encoder=encoder, settings=settings, budget=llm.budget, reranker=reranker
        ),
        "planner": EngineDeps(
            encoder=encoder,
            settings=settings,
            budget=llm.budget,
            reranker=reranker,
            planner=planner,
            prose=prose,
            checker=checker,
        ),
    }
    results: list[dict[str, Any]] = []
    with connect(role="app") as conn:
        conn.read_only = True
        snapshot = pin_current_snapshot(conn)
        for item in items:
            entry: dict[str, Any] = {
                "id": item["id"],
                "kind": item["kind"],
                "question": item["question"],
            }
            for name, deps in conditions.items():
                answer = answer_question(conn, snapshot, item["question"], deps)
                row = _row(answer)
                row["agreement"] = _agreement(item.get("expect", {}), row)
                entry[name] = row
                if answer.trace.get("llm_calls"):
                    time.sleep(args.pause)
            results.append(entry)
            p = entry["planner"]
            print(
                f"{item['id']} {item['kind']:<20} rules={entry['rules']['route']:<20}"
                f" planner={p['route']:<20} invoked={p['planner_invoked']!s:<5}"
                f" status={p['planner_status']} ms={p['planner_ms']}",
                flush=True,
            )
        conn.rollback()

    planner_rows = [r["planner"] for r in results]
    invoked = [r for r in planner_rows if r["planner_invoked"]]
    statuses: dict[str, int] = {}
    for r in invoked:
        statuses[r["planner_status"]] = statuses.get(r["planner_status"], 0) + 1
    planner_ms = sorted(r["planner_ms"] for r in invoked if r["planner_ms"] is not None)

    def agree(cond: str) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for r in results:
            for k, v in r[cond]["agreement"].items():
                out.setdefault(k, [0, 0])
                out[k][0] += int(v)
                out[k][1] += 1
        return out

    summary = {
        "questions": len(results),
        "planner_invoked": len(invoked),
        "planner_avoided": len(results) - len(invoked),
        "planner_status": statuses,
        "planner_ms_median": planner_ms[len(planner_ms) // 2] if planner_ms else None,
        "planner_ms_max": planner_ms[-1] if planner_ms else None,
        "planner_tokens_total": sum(r["planner_tokens"] for r in invoked),
        "contract_changed": sum(
            r["rules"]["groups"] != r["planner"]["groups"]
            or r["rules"]["goal"] != r["planner"]["goal"]
            or r["rules"]["constraints"] != r["planner"]["constraints"]
            or r["rules"]["risk_categories"] != r["planner"]["risk_categories"]
            for r in results
        ),
        "route_changed": sum(r["rules"]["route"] != r["planner"]["route"] for r in results),
        "agreement_rules": agree("rules"),
        "agreement_planner": agree("planner"),
    }
    report = {
        "snapshot_id": snapshot,
        "items_file": args.items,
        "planner_model": planner.model_id,
        "prose_model": prose.model_id if prose else "off (extractive in both conditions)",
        "provenance": "unvalidated_draft questions and expectations; not human-verified; not gold",
        "summary": summary,
        "results": results,
    }
    out = Path(args.out).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
