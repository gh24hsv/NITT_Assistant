"""Crawl CLI.

    python -m ingest.crawl freeze --policy config/crawl/corpus-2026-12.toml --run-id ID
    python -m ingest.crawl verify --run-dir PATH
    python -m ingest.crawl report --run-dir PATH
    python -m ingest.crawl finalize --run-dir PATH --corpus corpus-NAME
    python -m ingest.crawl verify --corpus-dir PATH

`freeze` resumes automatically if the run directory already has a manifest. Data goes to
``$NITT_DATA_DIR/manifests/<run-id>/`` and ``$NITT_DATA_DIR/objects/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from config.crawl import load_policy
from config.settings import get_settings
from ingest.crawl.coverage import write_report
from ingest.crawl.crawler import Crawler, RunPaths
from ingest.crawl.fetcher import Fetcher
from ingest.crawl.finalize import FinalizeError, finalize, verify_corpus
from ingest.crawl.manifest import verify_manifest
from ingest.crawl.rawstore import RawStore


def _data_dir() -> Path:
    data_dir = get_settings().data_dir
    if data_dir is None:
        raise SystemExit("NITT_DATA_DIR is not set (see .env.example)")
    return data_dir.resolve()


def code_version() -> tuple[str, bool]:
    """Current git commit and whether the working tree has uncommitted changes."""
    git = shutil.which("git")
    if git is None:
        return "unknown", True
    try:
        sha = subprocess.run(  # noqa: S603 - fixed argv, resolved git binary
            [git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603 - fixed argv, resolved git binary
            [git, "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, bool(status.strip())


def _freeze(args: argparse.Namespace) -> int:
    policy = load_policy(Path(args.policy))
    data_dir = _data_dir()
    paths = RunPaths(data_dir / "manifests" / args.run_id)
    with Fetcher.make_client(policy) as client:
        crawler = Crawler(
            policy,
            RawStore(data_dir),
            paths,
            args.run_id,
            Fetcher(policy, client),
            code_version=code_version(),
            progress=lambda line: print(line, flush=True),
        )
        stop = crawler.run()
    write_report(paths)
    digest = hashlib.sha256(paths.manifest.read_bytes()).hexdigest()
    (paths.run_dir / "MANIFEST.sha256").write_text(f"{digest}  manifest.jsonl\n", "utf-8")
    if crawler.backoff is not None:
        print(f"deferred: {crawler.backoff}; resume later with the same command")
    print(f"stopped: {stop}; report: {paths.run_dir / 'coverage.md'}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    store = RawStore(_data_dir())
    if args.corpus_dir:
        problems = verify_corpus(Path(args.corpus_dir), store)
        print(f"corpus {args.corpus_dir}: {'verified' if not problems else 'FAILED'}")
    else:
        run_dir = Path(args.run_dir)
        report = verify_manifest(run_dir / "manifest.jsonl", store)
        problems = report.problems
        expected = run_dir / "MANIFEST.sha256"
        if expected.exists():
            digest = hashlib.sha256((run_dir / "manifest.jsonl").read_bytes()).hexdigest()
            if expected.read_text("utf-8").split()[0] != digest:
                problems.append("manifest.jsonl does not match MANIFEST.sha256")
        print(f"{report.records} records, {report.objects_checked} objects checked")
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return 0 if not problems else 1


def _finalize(args: argparse.Namespace) -> int:
    data_dir = _data_dir()
    try:
        corpus = finalize(Path(args.run_dir), data_dir / args.corpus, RawStore(data_dir))
    except FinalizeError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(corpus, indent=2))
    return 0


def _report(args: argparse.Namespace) -> int:
    write_report(RunPaths(Path(args.run_dir)))
    print(Path(args.run_dir) / "coverage.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ingest.crawl")
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="crawl (or resume) and freeze a corpus run")
    freeze.add_argument("--policy", required=True)
    freeze.add_argument("--run-id", required=True)
    freeze.set_defaults(func=_freeze)
    verify = sub.add_parser("verify", help="verify a run or frozen corpus and its objects")
    target = verify.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-dir")
    target.add_argument("--corpus-dir")
    verify.set_defaults(func=_verify)
    report = sub.add_parser("report", help="rebuild a run's coverage report")
    report.add_argument("--run-dir", required=True)
    report.set_defaults(func=_report)
    final = sub.add_parser("finalize", help="freeze a verified run as an immutable corpus")
    final.add_argument("--run-dir", required=True)
    final.add_argument("--corpus", required=True, help="corpus-<name>, under NITT_DATA_DIR")
    final.set_defaults(func=_finalize)
    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
