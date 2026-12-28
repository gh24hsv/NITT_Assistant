"""Centralised configuration, read from the environment and an optional `.env` file.

Every setting has the prefix ``NITT_``. Secrets have no default and are never logged.
Institutional policy decisions that are still open become explicit TODO keys in the module
that first needs them (docs/development.md).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NITT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    db_host: str = "localhost"
    db_port: int = Field(default=55432, ge=1, le=65535)
    db_user: str = "nitt"
    db_password: SecretStr
    db_name: str = "nitt"
    # Least-privilege runtime logins. db_user is the migration owner only;
    # serving connects as the app login (read-only), ingest as the ingest login (append-only).
    # Passwords have no default; `python -m db.roles` creates or updates the logins.
    app_db_user: str = "nitt_app_login"
    app_db_password: SecretStr | None = None
    ingest_db_user: str = "nitt_ingest_login"
    ingest_db_password: SecretStr | None = None
    test_db_name: str = "nitt_test"
    # Root of datasets kept outside git (raw objects, manifests, frozen corpora, archives).
    # Relative paths resolve against the working directory. Required by crawl commands.
    data_dir: Path | None = None

    @field_validator("test_db_name")
    @classmethod
    def _test_db_name_is_disposable(cls, value: str) -> str:
        # Integration tests drop and recreate this database, so its name must say so.
        if not value.endswith("_test"):
            raise ValueError("NITT_TEST_DB_NAME must end in '_test'")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()  # required fields come from the environment
