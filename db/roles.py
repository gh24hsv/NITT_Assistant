"""Create or update the least-privilege runtime logins.

Run with the owner login: ``uv run python -m db.roles``. Logins are cluster-wide roles with
LOGIN, no superuser, database or role creation rights, and membership in exactly one group
role from migration 0003. Passwords come from settings and are never printed.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg import sql

from config.settings import Settings, get_settings
from db.connection import MissingCredentialsError, connect

LOGINS = (("app", "nitt_app"), ("ingest", "nitt_ingest"))


def ensure_login_roles(admin: psycopg.Connection[Any], settings: Settings) -> list[str]:
    """Create missing logins, (re)set their passwords and group membership. Returns names."""
    names = []
    for role, group in LOGINS:
        user = getattr(settings, f"{role}_db_user")
        secret = getattr(settings, f"{role}_db_password")
        if secret is None:
            raise MissingCredentialsError(f"NITT_{role.upper()}_DB_PASSWORD is not set")
        exists = admin.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,)).fetchone()
        verb = "ALTER" if exists else "CREATE"
        admin.execute(
            sql.SQL(
                "{} ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS"
                " INHERIT PASSWORD {}"
            ).format(
                sql.SQL(verb),
                sql.Identifier(user),
                sql.Literal(secret.get_secret_value()),
            )
        )
        admin.execute(sql.SQL("GRANT {} TO {}").format(sql.Identifier(group), sql.Identifier(user)))
        names.append(user)
    return names


def main() -> None:
    settings = get_settings()
    with connect(autocommit=True, settings=settings) as admin:
        names = ensure_login_roles(admin, settings)
    print("login roles ready:", ", ".join(names))  # names only, never passwords


if __name__ == "__main__":
    main()
