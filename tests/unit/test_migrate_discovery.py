"""Migration discovery and history checks, without a database."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from db.migrate import Migration, MigrationError, _check_history, discover


def _dir(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    return tmp_path


def _m(version: str, name: str, body: str = "SELECT 1;") -> Migration:
    raw = body.encode()
    return Migration(version, name, hashlib.sha256(raw).hexdigest(), raw)


def test_orders_by_version_and_ignores_non_sql(tmp_path: Path) -> None:
    d = _dir(tmp_path, {"0010_b.sql": "SELECT 1;", "0002_a.sql": "SELECT 1;", "README.md": "x"})
    assert [m.filename for m in discover(d)] == ["0002_a.sql", "0010_b.sql"]


@pytest.mark.parametrize("name", ["1_a.sql", "0001-a.sql", "0001_A.sql", "abcd_a.sql"])
def test_rejects_bad_filenames(tmp_path: Path, name: str) -> None:
    with pytest.raises(MigrationError, match="bad migration filename"):
        discover(_dir(tmp_path, {name: "SELECT 1;"}))


def test_rejects_duplicate_versions(tmp_path: Path) -> None:
    with pytest.raises(MigrationError, match="duplicate"):
        discover(_dir(tmp_path, {"0001_a.sql": "SELECT 1;", "0001_b.sql": "SELECT 2;"}))


def test_rejects_empty_files(tmp_path: Path) -> None:
    with pytest.raises(MigrationError, match="empty"):
        discover(_dir(tmp_path, {"0001_a.sql": "  \n"}))


@pytest.mark.parametrize("stmt", ["BEGIN;", "COMMIT;", "rollback;", "START TRANSACTION;"])
def test_rejects_transaction_control(tmp_path: Path, stmt: str) -> None:
    with pytest.raises(MigrationError, match="transaction control"):
        discover(_dir(tmp_path, {"0001_a.sql": f"CREATE TABLE t (a int);\n{stmt}\n"}))


def test_allows_plpgsql_blocks(tmp_path: Path) -> None:
    body = (
        "CREATE FUNCTION f() RETURNS int LANGUAGE plpgsql AS $$\nBEGIN\n    RETURN 1;\nEND;\n$$;\n"
    )
    assert len(discover(_dir(tmp_path, {"0001_a.sql": body}))) == 1


def test_checksum_is_sha256_of_file_bytes(tmp_path: Path) -> None:
    (m,) = discover(_dir(tmp_path, {"0001_a.sql": "SELECT 1;"}))
    assert m.sha256 == hashlib.sha256(b"SELECT 1;").hexdigest()


def test_history_returns_pending_after_applied() -> None:
    a, b = _m("0001", "0001_a.sql"), _m("0002", "0002_b.sql")
    assert _check_history([a, b], {"0001": (a.filename, a.sha256)}) == [b]


def test_history_rejects_edited_renamed_missing_and_out_of_order() -> None:
    a, b = _m("0001", "0001_a.sql"), _m("0002", "0002_b.sql")
    with pytest.raises(MigrationError, match="checksum"):
        _check_history([a], {"0001": (a.filename, "0" * 64)})
    with pytest.raises(MigrationError, match="renamed"):
        _check_history([a], {"0001": ("0001_old.sql", a.sha256)})
    with pytest.raises(MigrationError, match="missing"):
        _check_history([b], {"0001": (a.filename, a.sha256), "0002": (b.filename, b.sha256)})
    with pytest.raises(MigrationError, match="numbered below"):
        _check_history([a, b], {"0002": (b.filename, b.sha256)})


def test_repository_migrations_are_valid() -> None:
    names = [m.filename for m in discover()]
    assert names[:3] == [
        "0001_evidence.sql",
        "0002_snapshots.sql",
        "0003_immutability_and_roles.sql",
    ]
