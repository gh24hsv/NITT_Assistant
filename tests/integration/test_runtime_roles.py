"""Least-privilege runtime logins: serving is read-only, ingest append-only,
and neither login has superuser or administrative rights. Uses separate *_test login names
so the developer's real logins are never touched."""

from __future__ import annotations

import secrets
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import errors
from pydantic import SecretStr

from config.settings import Settings, get_settings
from db.connection import MissingCredentialsError, connect
from db.roles import ensure_login_roles
from tests.factories import insert_block, insert_document, insert_parse_revision

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def role_settings() -> Settings:
    settings = get_settings().model_copy(
        update={
            "app_db_user": "nitt_app_login_test",
            "app_db_password": SecretStr(secrets.token_urlsafe(24)),
            "ingest_db_user": "nitt_ingest_login_test",
            "ingest_db_password": SecretStr(secrets.token_urlsafe(24)),
        }
    )
    with connect("postgres", autocommit=True) as admin:
        ensure_login_roles(admin, settings)
    return settings


@pytest.fixture
def app(test_db: str, role_settings: Settings) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with connect(test_db, settings=role_settings, role="app") as conn:
        yield conn


@pytest.fixture
def ingest(
    test_db: str, role_settings: Settings
) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with connect(test_db, settings=role_settings, role="ingest") as conn:
        yield conn
        conn.rollback()


def test_logins_have_no_administrative_rights(test_db: str, role_settings: Settings) -> None:
    with connect(test_db) as owner:
        for user, group in (
            (role_settings.app_db_user, "nitt_app"),
            (role_settings.ingest_db_user, "nitt_ingest"),
        ):
            row = owner.execute(
                "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls,"
                " rolcanlogin FROM pg_roles WHERE rolname = %s",
                (user,),
            ).fetchone()
            assert row == (False, False, False, False, False, True)
            groups = owner.execute(
                "SELECT g.rolname FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid"
                " JOIN pg_roles u ON u.oid = m.member WHERE u.rolname = %s",
                (user,),
            ).fetchall()
            assert groups == [(group,)]


def test_app_login_reads_but_cannot_write(app: psycopg.Connection[tuple[object, ...]]) -> None:
    assert app.execute("SELECT count(*) FROM snapshot").fetchone() is not None
    with pytest.raises(errors.InsufficientPrivilege):
        app.execute("INSERT INTO chunking_config (chunker_version) VALUES ('x')")
    app.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app.execute("UPDATE app_state SET current_snapshot = current_snapshot")
    app.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app.execute("SELECT * FROM schema_migrations")


def test_ingest_login_appends_but_cannot_rewrite_evidence(
    ingest: psycopg.Connection[tuple[object, ...]],
) -> None:
    doc = insert_document(ingest, url="https://www.nitt.edu/roles-test")
    rev = insert_parse_revision(ingest, doc.doc_version_id)
    block = insert_block(ingest, rev, 0)
    with pytest.raises(errors.InsufficientPrivilege):
        ingest.execute("UPDATE block SET text = 'changed' WHERE block_id = %s", (block,))
    ingest.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        ingest.execute("DELETE FROM raw_object")


def test_missing_password_is_an_explicit_error(test_db: str) -> None:
    settings = get_settings().model_copy(update={"app_db_password": None})
    with pytest.raises(MissingCredentialsError, match="NITT_APP_DB_PASSWORD"):
        connect(test_db, settings=settings, role="app")
