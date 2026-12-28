"""Ingest CLI. Each stage is a separate process; run them in order:

    python -m ingest load     --selection eval/devsets/a6-dev-2026-12-v1.json --label LABEL
    python -m ingest parse    --selection ... --label LABEL [--include FILE]
    python -m ingest chunk    --selection ... --label LABEL [--include FILE]
    python -m ingest embed    --selection ... --label LABEL [--include FILE]
    python -m ingest snapshot --selection ... --label LABEL [--include FILE] [--publish]
    python -m ingest status   --label LABEL

``--include`` restricts the selection to raw sha256 prefixes listed one per line (e.g. a
smoke-test subset). Every stage connects as the append-only ingest login and prints a JSON
stage report (outcomes, seconds, peak RSS) as its last line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import psycopg

from config.ingest import IngestSettings, chunk_v3
from config.settings import get_settings
from db.connection import connect
from ingest.crawl.rawstore import RawStore
from ingest.load import SelectedRecord, load_selection, read_selection
from ingest.parser_base import parser_identity
from ingest.pipeline import (
    DocVersion,
    StageReport,
    chunk_stage,
    current_revisions,
    embed_stage,
    parse_stage,
    peak_rss_mb,
    selection_doc_versions,
    snapshot_stage,
)


def _data_dir() -> Path:
    data_dir = get_settings().data_dir
    if data_dir is None:
        raise SystemExit("NITT_DATA_DIR is not set (see .env.example)")
    return data_dir.resolve()


def _selection(args: argparse.Namespace) -> list[SelectedRecord]:
    selection = read_selection(Path(args.selection))
    if args.include:
        prefixes = [ln.strip() for ln in Path(args.include).read_text().splitlines() if ln.strip()]
        selection = [s for s in selection if any(s.raw_sha256.startswith(p) for p in prefixes)]
        if len(selection) != len(prefixes):
            raise SystemExit(f"--include matched {len(selection)} of {len(prefixes)} prefixes")
    return selection


def _titles(
    conn: psycopg.Connection[Any], docs: list[DocVersion], revisions: dict[int, tuple[int, str]]
) -> dict[int, str]:
    titles = {}
    for doc in docs:
        title = None
        if doc.doc_version_id in revisions:
            row = conn.execute(
                "SELECT diagnostics->>'title' FROM parse_revision WHERE parse_revision_id = %s",
                (revisions[doc.doc_version_id][0],),
            ).fetchone()
            title = row[0] if row else None
        if not title:
            path = urlsplit(doc.canonical_url).path.rstrip("/")
            title = unquote(path.rsplit("/", 1)[-1]) or urlsplit(doc.canonical_url).hostname or ""
        titles[doc.doc_version_id] = title
    return titles


def _emit(report: StageReport) -> None:
    # not dataclasses.asdict: it would rebuild the Counter from (key, count) tuples
    print(json.dumps({**vars(report), "outcomes": dict(report.outcomes)}, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ingest")
    ap.add_argument("stage", choices=["load", "parse", "chunk", "embed", "snapshot", "status"])
    ap.add_argument("--selection")
    ap.add_argument("--label", required=True, help="run label recorded with every outcome")
    ap.add_argument("--include", help="file of raw sha256 prefixes restricting the selection")
    ap.add_argument("--publish", action="store_true", help="publish the snapshot if valid")
    ap.add_argument("--snapshot-label", help="snapshot label (default: the run label)")
    ap.add_argument(
        "--chunker",
        choices=["v2", "v3"],
        default="v3",
        help="chunking config: v3 (token-bounded tables, the default) or v2 (word-bounded)",
    )
    args = ap.parse_args(argv)
    settings = IngestSettings()
    if args.chunker == "v3":
        settings = settings.model_copy(update={"chunk": chunk_v3(settings.embedding)})
    data_dir = _data_dir()

    with connect(role="ingest") as conn:
        conn.autocommit = True  # each stage manages its own per-document transactions
        if args.stage == "status":
            rows = conn.execute(
                "SELECT stage, outcome, count(*) FROM ingest_event WHERE run_label = %s"
                " GROUP BY 1, 2 ORDER BY 1, 2",
                (args.label,),
            ).fetchall()
            print(json.dumps([list(r) for r in rows]))
            return 0
        if not args.selection:
            raise SystemExit("--selection is required")
        selection = _selection(args)
        if args.stage == "load":
            started = time.perf_counter()
            loaded = load_selection(
                conn, selection, data_dir, args.label, settings.default_max_interval_days
            )
            outcomes: dict[str, int] = {}
            for item in loaded:
                outcomes[item.outcome] = outcomes.get(item.outcome, 0) + 1
            failed = [
                f"{i.selected.raw_sha256[:10]}: {i.detail}" for i in loaded if i.outcome == "failed"
            ]
            print(
                json.dumps(
                    {
                        "stage": "load",
                        "outcomes": outcomes,
                        "failed": failed,
                        "seconds": round(time.perf_counter() - started, 1),
                    }
                )
            )
            return 1 if failed else 0

        docs = selection_doc_versions(conn, selection)
        if len(docs) != len(selection):
            print(
                f"warning: {len(selection)} selected, {len(docs)} loaded; run `load` first",
                file=sys.stderr,
            )
        if args.stage == "parse":
            from ingest.parse import DoclingParser

            def factory() -> DoclingParser:
                parser = DoclingParser(settings.parse)
                started = time.perf_counter()
                parser.warm_up()
                print(f"parser warm-up {time.perf_counter() - started:.1f}s rss={peak_rss_mb()}MB")
                return parser

            report = parse_stage(conn, docs, factory, RawStore(data_dir), args.label)
            _emit(report)
            return 0

        name, version, config_hash = parser_identity(settings.parse)
        revisions = current_revisions(conn, docs, name, version, config_hash)
        if args.stage == "chunk":
            counter = None
            if settings.chunk.max_tokens is not None:
                from workers.inference import TokenCounter

                counter = TokenCounter(settings.embedding.spec())
                if counter.name != settings.chunk.token_counter:
                    raise SystemExit("chunking token counter does not match the embedding model")
            chunk_report, _ = chunk_stage(
                conn, revisions, _titles(conn, docs, revisions), settings, args.label, counter
            )
            _emit(chunk_report)
            return 0
        from ingest.chunk import ensure_chunking_config

        with conn.transaction():
            chunking_config_id = ensure_chunking_config(conn, settings.chunk)
        if args.stage == "embed":
            from workers.inference import DenseEmbedder

            emb = settings.embedding
            encoder = DenseEmbedder(emb.spec(), device=emb.device, batch_size=emb.batch_size)
            runtime = {
                "device": encoder.device,
                "batch_size": emb.batch_size,
                "load_seconds": encoder.load_seconds,
            }
            embed_report, _ = embed_stage(
                conn, revisions, chunking_config_id, encoder, args.label, runtime
            )
            embed_report.detail["truncated_inputs"] = encoder.truncated
            _emit(embed_report)
            return 0
        # snapshot
        from ingest.embed import ensure_embedding_config

        with conn.transaction():
            embedding_config_id = ensure_embedding_config(conn, settings.embedding.spec())
        validation = snapshot_stage(
            conn,
            args.snapshot_label or args.label,
            revisions,
            chunking_config_id,
            embedding_config_id,
            settings,
            args.label,
            args.publish,
        )
        print(
            json.dumps(
                asdict(validation)
                | {"ok": validation.ok, "published": args.publish and validation.ok}
            )
        )
        return 0 if validation.ok else 1


if __name__ == "__main__":
    sys.exit(main())
