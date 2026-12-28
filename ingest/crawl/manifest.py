"""Append-only JSONL crawl manifest and its verification.

Each line is one `FetchRecord`, appended with flush + fsync. A crash can leave at most a
torn final line (no trailing newline); `repair_tail` removes it before a run resumes, so
resumption never yields a corrupted or duplicated entry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from contracts.crawl import FetchOutcome, FetchRecord
from ingest.crawl.rawstore import CorruptObjectError, RawStore


class ManifestError(Exception):
    """The manifest is malformed or inconsistent."""


def repair_tail(path: Path) -> bool:
    """Drop a torn final line. Returns True if something was removed."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    keep = data[: data.rfind(b"\n") + 1]
    with path.open("r+b") as handle:
        handle.truncate(len(keep))
        handle.flush()
        os.fsync(handle.fileno())
    return True


def read_manifest(path: Path) -> list[FetchRecord]:
    if not path.exists():
        return []
    records = []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ManifestError(f"{path} has a torn final line; resume the run to repair it")
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            records.append(FetchRecord.model_validate_json(line))
        except ValueError as exc:
            raise ManifestError(f"{path}:{number}: {exc}") from exc
    return records


class ManifestWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: FetchRecord) -> None:
        line = record.model_dump_json().encode("utf-8") + b"\n"
        with self.path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


@dataclass
class VerifyReport:
    records: int = 0
    objects_checked: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_manifest(path: Path, store: RawStore) -> VerifyReport:
    """Check schema, unique ids, one terminal record per URL, and every stored object."""
    report = VerifyReport()
    try:
        records = read_manifest(path)
    except ManifestError as exc:
        report.problems.append(str(exc))
        return report
    report.records = len(records)
    ids: set[int] = set()
    urls: set[str] = set()
    checked: set[str] = set()
    for record in records:
        if record.record_id in ids:
            report.problems.append(f"duplicate record_id {record.record_id}")
        ids.add(record.record_id)
        key = record.canonical_url or f"raw:{record.discovered_url}"
        if key in urls:
            report.problems.append(f"more than one record for {key}")
        urls.add(key)
        if record.outcome is FetchOutcome.FETCHED and record.sha256 not in checked:
            assert record.sha256 is not None  # guaranteed by FetchRecord validation
            checked.add(record.sha256)
            try:
                store.verify(record.sha256)
            except CorruptObjectError as exc:
                report.problems.append(f"record {record.record_id}: {exc}")
    report.objects_checked = len(checked)
    if sorted(ids) != list(range(1, len(records) + 1)):
        report.problems.append("record ids are not contiguous from 1")
    return report
