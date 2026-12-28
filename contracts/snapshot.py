"""Snapshot types."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

from contracts.ids import ChunkingConfigId, DocVersionId, ParseRevisionId, SnapshotId


class SnapshotState(StrEnum):
    STAGING = "staging"
    PUBLISHED = "published"
    RETIRED = "retired"


class Snapshot(BaseModel):
    """One snapshot: a set of memberships over immutable rows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: SnapshotId
    state: SnapshotState
    created_at: datetime
    published_at: datetime | None
    parent_id: SnapshotId | None
    chunking_config_id: ChunkingConfigId | None
    label: str | None
    pinned_by: tuple[str, ...]

    @model_validator(mode="after")
    def _timestamps_are_aware_and_consistent(self) -> Snapshot:
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        if self.published_at is not None and self.published_at.tzinfo is None:
            raise ValueError("published_at must be timezone-aware")
        if (self.state is SnapshotState.STAGING) != (self.published_at is None):
            raise ValueError("published_at is set exactly when the snapshot is not staging")
        return self


class SnapshotDocument(BaseModel):
    """A document version and the parse revision a snapshot selects for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_version_id: DocVersionId
    parse_revision_id: ParseRevisionId
