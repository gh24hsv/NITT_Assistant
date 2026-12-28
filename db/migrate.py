"""Forward-only SQL migration runner.

Rules:
- Files are ``db/migrations/NNNN_lower_snake_name.sql`` and run in numeric order.
- Each file runs in its own transaction together with its bookkeeping row, so a
  failed file is rolled back completely and never recorded as applied.
- Files must not contain their own transaction control (BEGIN/COMMIT/ROLLBACK).
- The sha256 of every applied file is recorded. An applied file that was edited,
  renamed or deleted stops the run; so does a new file numbered below an applied one.
- A session-level advisory lock serialises concurrent runs against one database.

Usage: ``python -m db.migrate [--dbname NAME]``
"""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

# Arbitrary fixed 64-bit key for pg_advisory_lock; identifies "nitt-assistant migrations".
ADVISORY_LOCK_KEY = 0x6E697474_6D696772

_NAME = re.compile(r"^(?P<version>\d{4})_[a-z0-9_]+\.sql$")
# "END;" is not listed: it also closes PL/pgSQL blocks inside function bodies.
_TXN_CONTROL = re.compile(
    r"^\s*(BEGIN|COMMIT|ROLLBACK|START\s+TRANSACTION|SAVEPOINT|RELEASE)\b[^;\n]*;",
    re.IGNORECASE | re.MULTILINE,
)

_BOOKKEEPING_DDL = b"""
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    char(4) PRIMARY KEY,
    filename   text NOT NULL UNIQUE,
    sha256     char(64) NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(Exception):
    """The migration set or the database's migration history is inconsistent."""


@dataclass(frozen=True)
class Migration:
    version: str
    filename: str
    sha256: str
    sql: bytes


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Read and validate all migration files in `directory`, ordered by version."""
    found: dict[str, Migration] = {}
    for path in directory.iterdir():
        if path.suffix != ".sql":
            continue
        match = _NAME.match(path.name)
        if match is None:
            raise MigrationError(f"bad migration filename: {path.name}")
        version = match["version"]
        if version in found:
            raise MigrationError(
                f"duplicate migration version {version}: {found[version].filename}, {path.name}"
            )
        sql = path.read_bytes()
        text = sql.decode("utf-8")
        if not text.strip():
            raise MigrationError(f"empty migration: {path.name}")
        if _TXN_CONTROL.search(text):
            raise MigrationError(
                f"{path.name} contains transaction control; the runner owns transactions"
            )
        found[version] = Migration(version, path.name, hashlib.sha256(sql).hexdigest(), sql)
    return [found[v] for v in sorted(found)]


def _check_history(
    migrations: list[Migration], applied: dict[str, tuple[str, str]]
) -> list[Migration]:
    """Validate applied history against the files; return the pending migrations."""
    by_version = {m.version: m for m in migrations}
    for version, (filename, sha256) in sorted(applied.items()):
        current = by_version.get(version)
        if current is None:
            raise MigrationError(f"applied migration {filename} is missing from the directory")
        if current.filename != filename:
            raise MigrationError(f"applied migration {filename} was renamed to {current.filename}")
        if current.sha256 != sha256:
            raise MigrationError(f"applied migration {filename} was edited (checksum mismatch)")
    pending = [m for m in migrations if m.version not in applied]
    if pending and applied and pending[0].version < max(applied):
        raise MigrationError(
            f"{pending[0].filename} is numbered below the latest applied migration "
            f"{applied[max(applied)][0]}; add a new, higher-numbered file instead"
        )
    return pending


def migrate(conn: psycopg.Connection[Any], migrations: list[Migration]) -> list[str]:
    """Apply pending migrations. Returns the filenames applied by this call.

    `conn` must be in autocommit mode; the runner opens one transaction per file.
    """
    if not conn.autocommit:
        raise MigrationError("migrate() needs an autocommit connection")
    applied_now: list[str] = []
    conn.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK_KEY,))
    try:
        with conn.transaction():
            conn.execute(_BOOKKEEPING_DDL)
        rows = conn.execute("SELECT version, filename, sha256 FROM schema_migrations").fetchall()
        applied = {row[0]: (row[1], row[2]) for row in rows}
        for migration in _check_history(migrations, applied):
            with conn.transaction():
                conn.execute(migration.sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version, filename, sha256) VALUES (%s, %s, %s)",
                    (migration.version, migration.filename, migration.sha256),
                )
            applied_now.append(migration.filename)
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
    return applied_now


def main(argv: list[str] | None = None) -> int:
    from db.connection import connect

    parser = argparse.ArgumentParser(description="Apply pending SQL migrations.")
    parser.add_argument("--dbname", help="database name (default: NITT_DB_NAME)")
    args = parser.parse_args(argv)
    migrations = discover()
    with connect(args.dbname, autocommit=True) as conn:
        applied = migrate(conn, migrations)
    for filename in applied:
        print(f"applied {filename}")
    print(f"{len(applied)} applied, {len(migrations)} total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
