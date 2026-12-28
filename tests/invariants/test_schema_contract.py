"""Schema contract: triggers and grants match the I1/I2 policy for every table.

Every table in the public schema must be classified below, so a migration that adds a table
fails this test until its immutability triggers and grants are decided and declared.
"""

from __future__ import annotations

import pytest

from tests.factories import Conn

pytestmark = pytest.mark.db

# Immutable version / evidence tables (I1): UPDATE always rejected, DELETE only on the GC path.
VERSION_TABLES = frozenset(
    {
        "raw_object",
        "fetch_log",
        "document_version",
        "parse_revision",
        "block",
        "block_dependency",
        "chunking_config",
        "chunk",
        "chunk_block",
        "embedding_config",
        "chunk_embedding",
        "ingest_event",
    }
)
# Snapshot membership (I2): changes only while the snapshot is staging.
MEMBERSHIP_TABLES = frozenset({"snapshot_parse_revision", "snapshot_embedding_config"})
# Mutable by design, each guarded or limited to crawl state.
MUTABLE_TABLES = frozenset({"source", "snapshot", "app_state"})
# Migration bookkeeping: owner only, no application role access.
INTERNAL_TABLES = frozenset({"schema_migrations"})
APP_TABLES = VERSION_TABLES | MEMBERSHIP_TABLES | MUTABLE_TABLES

PRIVILEGES = ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE")
EXPECTED: dict[str, dict[str, frozenset[str]]] = {
    "nitt_app": {t: frozenset({"SELECT"}) for t in APP_TABLES},
    "nitt_ingest": {
        **{t: frozenset({"SELECT", "INSERT"}) for t in VERSION_TABLES},
        **{t: frozenset({"SELECT", "INSERT", "DELETE"}) for t in MEMBERSHIP_TABLES},
        "source": frozenset({"SELECT", "INSERT", "UPDATE"}),
        "snapshot": frozenset({"SELECT", "INSERT", "UPDATE"}),
        "app_state": frozenset({"SELECT", "UPDATE"}),
    },
    "nitt_maintenance": {
        **{t: frozenset({"SELECT", "DELETE"}) for t in VERSION_TABLES | MEMBERSHIP_TABLES},
        "snapshot": frozenset({"SELECT", "DELETE"}),
        "source": frozenset({"SELECT"}),
        "app_state": frozenset({"SELECT"}),
    },
}


def _tables(db: Conn) -> set[str]:
    rows = db.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    return {r[0] for r in rows}


def _triggers(db: Conn, table: str) -> dict[str, str]:
    rows = db.execute(
        "SELECT t.tgname, p.proname FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid"
        " WHERE t.tgrelid = %s::regclass AND NOT t.tgisinternal",
        (table,),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def test_every_table_is_classified(db: Conn) -> None:
    classified = APP_TABLES | INTERNAL_TABLES
    assert _tables(db) == classified, "classify new tables in test_schema_contract.py"


@pytest.mark.parametrize("table", sorted(VERSION_TABLES))
def test_version_tables_reject_mutation(db: Conn, table: str) -> None:
    triggers = _triggers(db, table)
    assert triggers.get(f"{table}_immutable") == "forbid_mutation"
    assert triggers.get(f"{table}_no_truncate") == "forbid_truncate"


@pytest.mark.parametrize("table", sorted(MEMBERSHIP_TABLES))
def test_membership_tables_change_only_while_staging(db: Conn, table: str) -> None:
    triggers = _triggers(db, table)
    assert triggers.get(f"{table}_guard") == "guard_snapshot_membership"
    assert triggers.get(f"{table}_no_truncate") == "forbid_truncate"


@pytest.mark.parametrize("table", sorted(MUTABLE_TABLES))
def test_mutable_tables_cannot_be_truncated(db: Conn, table: str) -> None:
    assert _triggers(db, table).get(f"{table}_no_truncate") == "forbid_truncate"


@pytest.mark.parametrize("role", sorted(EXPECTED))
def test_role_grants_match_the_policy(db: Conn, role: str) -> None:
    actual: dict[str, frozenset[str]] = {}
    for table in sorted(APP_TABLES | INTERNAL_TABLES):
        granted = frozenset(
            p
            for p in PRIVILEGES
            if db.execute("SELECT has_table_privilege(%s, %s, %s)", (role, table, p)).fetchone()
            == (True,)
        )
        if granted:
            actual[table] = granted
    assert actual == EXPECTED[role]
