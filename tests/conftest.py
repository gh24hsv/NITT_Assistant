"""Shared fixtures.

Database tests run against real PostgreSQL (no mocks). If the server is unreachable they
FAIL with a "BLOCKED:" message; they never skip.
"""

from __future__ import annotations

import ipaddress
import socket
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from psycopg import sql

from config.settings import get_settings
from db.connection import connect
from db.migrate import discover, migrate

Conn = psycopg.Connection[tuple[Any, ...]]

_LOCAL_NAMES = frozenset({"localhost"})


@pytest.fixture(autouse=True)
def _no_external_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never reach the internet: Python-level name resolution is
    limited to IP literals and localhost, so a stray nitt.edu URL fails loudly."""
    real = socket.getaddrinfo

    def guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else str(host)
        try:
            ipaddress.ip_address(name)
        except ValueError:
            if name.lower() not in _LOCAL_NAMES:
                raise socket.gaierror(
                    socket.EAI_NONAME, f"tests may not resolve {name!r}"
                ) from None
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)


def _admin() -> Conn:
    try:
        return connect("postgres", autocommit=True)
    except psycopg.OperationalError as exc:
        pytest.fail(f"BLOCKED: PostgreSQL is unreachable (run `make db-up`): {exc}")


def create_database(name: str) -> None:
    if not name.startswith(get_settings().test_db_name):
        raise ValueError(f"refusing to manage non-test database {name!r}")
    with _admin() as admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def drop_database(name: str) -> None:
    if not name.startswith(get_settings().test_db_name):
        raise ValueError(f"refusing to manage non-test database {name!r}")
    with _admin() as admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )


def _migrated_database(name: str) -> None:
    create_database(name)
    with connect(name, autocommit=True) as conn:
        migrate(conn, discover())


@pytest.fixture(scope="session")
def test_db() -> str:
    """The shared test database: dropped, recreated and migrated once per session."""
    name = get_settings().test_db_name
    _migrated_database(name)
    return name


@pytest.fixture
def db(test_db: str) -> Iterator[Conn]:
    """A transaction on the shared test database, rolled back after the test."""
    conn = connect(test_db)
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


@pytest.fixture
def fresh_db() -> Iterator[str]:
    """A private, freshly migrated database for tests that must commit."""
    name = f"{get_settings().test_db_name}_{uuid.uuid4().hex[:8]}"
    _migrated_database(name)
    try:
        yield name
    finally:
        drop_database(name)


@pytest.fixture
def empty_db() -> Iterator[str]:
    """A private, empty database (no migrations) for migration-runner tests."""
    name = f"{get_settings().test_db_name}_{uuid.uuid4().hex[:8]}"
    create_database(name)
    try:
        yield name
    finally:
        drop_database(name)
