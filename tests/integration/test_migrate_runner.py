"""Migration runner against a real database: ordering, idempotence, checksums,
rollback on failure, and concurrent runs."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from psycopg import errors

from db.connection import connect
from db.migrate import MigrationError, discover, migrate

pytestmark = pytest.mark.db


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(exist_ok=True)
    for name, body in files.items():
        (directory / name).write_text(body)
    return directory


def _applied(dbname: str) -> list[str]:
    with connect(dbname) as conn:
        rows = conn.execute("SELECT filename FROM schema_migrations ORDER BY version").fetchall()
    return [r[0] for r in rows]


def _table_exists(dbname: str, table: str) -> bool:
    with connect(dbname) as conn:
        row = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (table,)).fetchone()
    assert row is not None
    return bool(row[0])


def _run(dbname: str, directory: Path) -> list[str]:
    with connect(dbname, autocommit=True) as conn:
        return migrate(conn, discover(directory))


def test_applies_in_order_once(empty_db: str, tmp_path: Path) -> None:
    d = _write(
        tmp_path / "m",
        {
            "0002_add_col.sql": "ALTER TABLE t ADD COLUMN b int;",
            "0001_create.sql": "CREATE TABLE t (a int);",
        },
    )
    assert _run(empty_db, d) == ["0001_create.sql", "0002_add_col.sql"]
    assert _run(empty_db, d) == []
    assert _applied(empty_db) == ["0001_create.sql", "0002_add_col.sql"]


def test_failed_migration_is_rolled_back_and_not_recorded(empty_db: str, tmp_path: Path) -> None:
    d = _write(
        tmp_path / "m",
        {
            "0001_ok.sql": "CREATE TABLE t1 (a int);",
            "0002_bad.sql": "CREATE TABLE t2 (a int);\nSELECT 1 / 0;",
        },
    )
    with pytest.raises(errors.DivisionByZero):
        _run(empty_db, d)
    assert _applied(empty_db) == ["0001_ok.sql"]
    assert _table_exists(empty_db, "t1")
    assert not _table_exists(empty_db, "t2")

    # The unrecorded file may be fixed and re-run.
    (d / "0002_bad.sql").write_text("CREATE TABLE t2 (a int);")
    assert _run(empty_db, d) == ["0002_bad.sql"]


def test_edited_applied_migration_stops_the_run(empty_db: str, tmp_path: Path) -> None:
    d = _write(tmp_path / "m", {"0001_create.sql": "CREATE TABLE t (a int);"})
    _run(empty_db, d)
    (d / "0001_create.sql").write_text("CREATE TABLE t (a bigint);")
    _write(d, {"0002_more.sql": "CREATE TABLE u (a int);"})
    with pytest.raises(MigrationError, match="checksum"):
        _run(empty_db, d)
    assert not _table_exists(empty_db, "u")


def test_missing_applied_migration_stops_the_run(empty_db: str, tmp_path: Path) -> None:
    d = _write(tmp_path / "m", {"0001_create.sql": "CREATE TABLE t (a int);"})
    _run(empty_db, d)
    (d / "0001_create.sql").unlink()
    with pytest.raises(MigrationError, match="missing"):
        _run(empty_db, d)


def test_new_file_below_latest_applied_is_refused(empty_db: str, tmp_path: Path) -> None:
    d = _write(tmp_path / "m", {"0002_create.sql": "CREATE TABLE t (a int);"})
    _run(empty_db, d)
    _write(d, {"0001_late.sql": "CREATE TABLE late (a int);"})
    with pytest.raises(MigrationError, match="numbered below"):
        _run(empty_db, d)
    assert not _table_exists(empty_db, "late")


def test_requires_autocommit_connection(empty_db: str, tmp_path: Path) -> None:
    d = _write(tmp_path / "m", {"0001_create.sql": "CREATE TABLE t (a int);"})
    with connect(empty_db) as conn, pytest.raises(MigrationError, match="autocommit"):
        migrate(conn, discover(d))


def test_concurrent_runs_apply_each_migration_exactly_once(empty_db: str, tmp_path: Path) -> None:
    d = _write(
        tmp_path / "m",
        {
            "0001_slow.sql": "SELECT pg_sleep(0.5);\nCREATE TABLE t1 (a int);",
            "0002_next.sql": "CREATE TABLE t2 (a int);",
        },
    )
    results: list[list[str]] = []
    failures: list[BaseException] = []
    barrier = threading.Barrier(3)

    def worker() -> None:
        try:
            barrier.wait()
            results.append(_run(empty_db, d))
        except BaseException as exc:  # collected and asserted below
            failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert failures == []
    assert sorted(f for r in results for f in r) == ["0001_slow.sql", "0002_next.sql"]
    assert _applied(empty_db) == ["0001_slow.sql", "0002_next.sql"]


def test_repository_migrations_apply_cleanly(empty_db: str) -> None:
    with connect(empty_db, autocommit=True) as conn:
        applied = migrate(conn, discover())
    assert applied == [m.filename for m in discover()]
