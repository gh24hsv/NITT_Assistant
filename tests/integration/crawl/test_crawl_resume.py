"""Interrupted crawls resume to the same result with a consistent manifest."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from config.settings import get_settings
from contracts.crawl import CrawlRunInfo, FetchRecord
from ingest.crawl.__main__ import main
from ingest.crawl.crawler import PolicyMismatchError, record_key
from ingest.crawl.fetcher import Fetcher
from ingest.crawl.finalize import FinalizeError, finalize, verify_corpus
from ingest.crawl.manifest import ManifestWriter, read_manifest, verify_manifest
from tests.crawl_support import CrawlRun, Site, crawl, make_crawler, make_policy, page, serve


class CrashError(Exception):
    pass


class CrashingWriter(ManifestWriter):
    """Raises right after the n-th record is durably appended (before the checkpoint)."""

    def __init__(self, path: Path, crash_after: int) -> None:
        super().__init__(path)
        self.remaining = crash_after

    def append(self, record: FetchRecord) -> None:
        super().append(record)
        self.remaining -= 1
        if self.remaining == 0:
            raise CrashError


def _site() -> Site:
    site = Site()
    site.routes = {
        "/": page("/a/", "/b/", "/x/+login", "https://example.org/"),
        "/a/": page("/a/1/", "/a/2/", "/b/"),
        "/b/": page("/b/1/", "/departments/d/", "/"),
        "/a/1/": page("/a/2/", "/c/"),
        "/a/2/": page(),
        "/b/1/": page("/c/"),
        "/c/": page("/c/1/"),
        "/c/1/": page(),
        "/departments/d/": page("/admission/"),
        "/admission/": page(),
    }
    return site


def _outcomes(records: list[FetchRecord]) -> dict[str, tuple[str, str | None]]:
    return {record_key(r): (r.outcome.value, r.reason) for r in records}


@pytest.mark.parametrize("crash_after", [1, 2, 4, 7, 11])
def test_resume_after_crash_matches_an_uninterrupted_run(tmp_path: Path, crash_after: int) -> None:
    site = _site()
    with serve(site):
        policy = make_policy(site)
        reference = crawl(policy, tmp_path / "reference")

        data_dir = tmp_path / "interrupted"
        with Fetcher.make_client(policy) as client:
            crawler = make_crawler(policy, data_dir, client)
            crawler.writer = CrashingWriter(crawler.paths.manifest, crash_after)
            with pytest.raises(CrashError):
                crawler.run()
        manifest = crawler.paths.manifest
        with manifest.open("ab") as handle:  # a torn, half-written line
            handle.write(b'{"record_id": 999, "run_id": "test-ru')

        with Fetcher.make_client(policy) as client:
            resumed = make_crawler(policy, data_dir, client)
            assert resumed.run() == "frontier_exhausted"

        records = read_manifest(manifest)
        assert _outcomes(records) == _outcomes(reference.records)
        report = verify_manifest(manifest, resumed.store)
        assert report.ok, report.problems
        assert len({r.record_id for r in records}) == len(records)


def test_cli_verify_detects_a_corrupted_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    site = _site()
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    monkeypatch.setenv("NITT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert main(["verify", "--run-dir", str(run.paths.run_dir)]) == 0
        assert main(["report", "--run-dir", str(run.paths.run_dir)]) == 0
        assert (run.paths.run_dir / "coverage.md").read_text().startswith("# Crawl coverage")

        victim = next(r for r in run.records if r.sha256)
        assert victim.sha256 is not None
        run.store.path_for(victim.sha256).write_bytes(b"tampered")
        assert main(["verify", "--run-dir", str(run.paths.run_dir)]) == 1
        assert "corrupted" in capsys.readouterr().err
    finally:
        get_settings.cache_clear()


def test_resume_refuses_a_different_policy(tmp_path: Path) -> None:
    site = _site()
    with serve(site):
        crawl(make_policy(site, max_fetches=3), tmp_path)
        with pytest.raises(PolicyMismatchError):
            crawl(make_policy(site, max_fetches=4), tmp_path)


# --- finalize ------------------------------------------------------------------


def _finished_run(tmp_path: Path) -> CrawlRun:
    site = _site()
    with serve(site):
        run = crawl(make_policy(site), tmp_path)
    digest = hashlib.sha256(run.paths.manifest.read_bytes()).hexdigest()
    (run.paths.run_dir / "MANIFEST.sha256").write_text(f"{digest}  manifest.jsonl\n")
    return run


def test_finalize_freezes_a_verified_run_without_copying_objects(tmp_path: Path) -> None:
    run = _finished_run(tmp_path)
    objects_before = sorted(p for p in run.store.root.rglob("*") if p.is_file())
    corpus_dir = tmp_path / "corpus-test"
    corpus = finalize(run.paths.run_dir, corpus_dir, run.store)

    assert corpus["records"] == len(run.records)
    assert corpus["outcomes"]["excluded"] >= 2  # excluded and failed records are kept
    assert (corpus_dir / "manifest.jsonl").read_bytes() == run.paths.manifest.read_bytes()
    names = {p.name for p in corpus_dir.iterdir()}
    assert {"CORPUS.json", "SHA256SUMS", "manifest.jsonl", "run.json", "coverage.md"} <= names
    assert all(p.stat().st_size < 1_000_000 for p in corpus_dir.iterdir())
    assert sorted(p for p in run.store.root.rglob("*") if p.is_file()) == objects_before
    assert all(not os.access(p, os.W_OK) for p in corpus_dir.iterdir())
    assert verify_corpus(corpus_dir, run.store) == []

    with pytest.raises(FinalizeError, match="refusing to overwrite"):
        finalize(run.paths.run_dir, corpus_dir, run.store)

    victim = corpus_dir / "manifest.jsonl"
    victim.chmod(0o644)
    victim.write_bytes(victim.read_bytes().replace(b'"excluded"', b'"skipped"', 1))
    assert any("does not match" in p for p in verify_corpus(corpus_dir, run.store))
    corpus_dir.chmod(0o755)


def test_finalize_refuses_unverifiable_runs(tmp_path: Path) -> None:
    run = _finished_run(tmp_path)
    with pytest.raises(FinalizeError, match="corpus name"):
        finalize(run.paths.run_dir, tmp_path / "pilot", run.store)

    with run.paths.manifest.open("ab") as handle:  # manifest changed after the run stopped
        handle.write(run.paths.manifest.read_bytes().splitlines(keepends=True)[-1])
    with pytest.raises(FinalizeError):
        finalize(run.paths.run_dir, tmp_path / "corpus-a", run.store)
    assert not (tmp_path / "corpus-a").exists()


def test_finalize_refuses_dirty_code_and_corrupt_objects(tmp_path: Path) -> None:
    run = _finished_run(tmp_path)
    info = CrawlRunInfo.model_validate_json(run.paths.run_info.read_text())
    dirty = info.invocations[0].model_copy(update={"code_dirty": True})
    run.paths.run_info.write_text(
        info.model_copy(update={"invocations": (dirty,)}).model_dump_json()
    )
    with pytest.raises(FinalizeError, match="uncommitted"):
        finalize(run.paths.run_dir, tmp_path / "corpus-b", run.store)
    run.paths.run_info.write_text(info.model_dump_json())

    sha = next(r.sha256 for r in run.records if r.sha256)
    assert sha is not None
    run.store.path_for(sha).write_bytes(b"tampered")
    with pytest.raises(FinalizeError, match="verification failed"):
        finalize(run.paths.run_dir, tmp_path / "corpus-b", run.store)
    assert not (tmp_path / "corpus-b").exists()
