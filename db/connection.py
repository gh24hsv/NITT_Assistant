"""Connections to PostgreSQL, built from centralised settings.

``role`` picks the login: ``owner`` (migrations and tests only), ``app`` (read-only serving,
member of nitt_app) or ``ingest`` (append-only writer, member of nitt_ingest). Application
components never use the owner login.
"""

from __future__ import annotations

from typing import Any, Literal

import psycopg
from psycopg.conninfo import make_conninfo

from config.settings import Settings, get_settings

Role = Literal["owner", "app", "ingest"]


class MissingCredentialsError(RuntimeError):
    """The requested login has no password configured."""


def _credentials(s: Settings, role: Role) -> tuple[str, str]:
    if role == "owner":
        return s.db_user, s.db_password.get_secret_value()
    user, secret = (
        (s.app_db_user, s.app_db_password)
        if role == "app"
        else (s.ingest_db_user, s.ingest_db_password)
    )
    if secret is None:
        raise MissingCredentialsError(
            f"NITT_{role.upper()}_DB_PASSWORD is not set; run `python -m db.roles` after setting it"
        )
    return user, secret.get_secret_value()


def conninfo(
    dbname: str | None = None, settings: Settings | None = None, role: Role = "owner"
) -> str:
    """Return a libpq connection string for `dbname` (default: the main database)."""
    s = settings or get_settings()
    user, password = _credentials(s, role)
    return make_conninfo(
        host=s.db_host,
        port=s.db_port,
        user=user,
        password=password,
        dbname=dbname or s.db_name,
        application_name=f"nitt-assistant-{role}",
    )


def connect(
    dbname: str | None = None,
    *,
    autocommit: bool = False,
    settings: Settings | None = None,
    role: Role = "owner",
) -> psycopg.Connection[tuple[Any, ...]]:
    """Open a connection. Callers own it and must close it (use it as a context manager)."""
    return psycopg.connect(conninfo(dbname, settings, role), autocommit=autocommit)
