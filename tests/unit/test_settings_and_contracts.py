"""Configuration and contract validation, without a database."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import SecretStr, ValidationError

from config.settings import Settings
from contracts.ids import SnapshotId
from contracts.snapshot import Snapshot, SnapshotState
from db.connection import conninfo


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"db_password": SecretStr("pw"), **overrides}
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_password_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NITT_DB_PASSWORD", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_password_is_not_shown_in_repr() -> None:
    assert "pw" not in repr(_settings())


def test_test_database_name_must_be_disposable() -> None:
    with pytest.raises(ValidationError, match="_test"):
        _settings(test_db_name="nitt")


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NITT_DB_PORT", "6543")
    assert _settings().db_port == 6543


def test_conninfo_targets_the_requested_database() -> None:
    info = conninfo("nitt_test", settings=_settings(db_port=55433))
    assert "dbname=nitt_test" in info
    assert "port=55433" in info


def _snapshot(**overrides: object) -> Snapshot:
    values: dict[str, object] = {
        "snapshot_id": SnapshotId(1),
        "state": SnapshotState.PUBLISHED,
        "created_at": datetime(2026, 12, 2, tzinfo=UTC),
        "published_at": datetime(2026, 12, 2, tzinfo=UTC),
        "parent_id": None,
        "chunking_config_id": None,
        "label": "bootstrap",
        "pinned_by": (),
        **overrides,
    }
    return Snapshot.model_validate(values)


def test_snapshot_is_immutable() -> None:
    snap = _snapshot()
    with pytest.raises(ValidationError):
        snap.label = "changed"  # type: ignore[misc]


def test_snapshot_rejects_naive_datetimes() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        _snapshot(created_at=datetime(2026, 12, 2))


def test_snapshot_published_at_matches_state() -> None:
    with pytest.raises(ValidationError, match="published_at"):
        _snapshot(state=SnapshotState.STAGING)
    with pytest.raises(ValidationError, match="published_at"):
        _snapshot(published_at=None)


def test_inference_resources_are_configurable_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from config.answer import AnswerSettings
    from config.llm import LLMSettings

    env = {
        "NITT_ANSWER_PROSE_ENABLED": "false",
        "NITT_ANSWER_RERANK__ENABLED": "false",
        "NITT_ANSWER_RERANK__DEVICE": "cpu",
        "NITT_ANSWER_NLI__DEVICE": "cpu",
        "NITT_ANSWER_QUERY_ENCODER_DEVICE": "cpu",
        "NITT_ANSWER_QUERY_ENCODER_HALF_PRECISION": "false",
        "NITT_ANSWER_REQUEST_DEADLINE_S": "8",
        "NITT_LLM_BUDGET__MAX_TOTAL_TOKENS": "6000",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    answer = AnswerSettings(_env_file=None)
    assert not answer.prose_enabled
    assert not answer.rerank.enabled
    assert answer.rerank.device == "cpu"
    assert answer.nli.device == "cpu"
    assert answer.query_encoder_device == "cpu"
    assert not answer.query_encoder_half_precision
    assert answer.request_deadline_s == 8.0
    # pinned model identities keep their defaults when only resources change
    assert answer.rerank.model_revision.startswith("c5ee24cb")
    assert answer.nli.model_revision.startswith("6c749ce3")
    assert LLMSettings(_env_file=None).budget.max_total_tokens == 6000
