"""Retrieval representation identity.

A snapshot serves exactly one chunking config and one embedding config. ``config_hash`` is
computed over everything that changes the vectors, so two configs are equal exactly when
their vectors are interchangeable; a changed field yields a new embedding_config row.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.ids import ChunkingConfigId, EmbeddingConfigId, SnapshotId


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_revision: str = Field(min_length=1)  # exact weights, e.g. a Hugging Face commit
    dims: int = Field(gt=0)
    normalized: bool
    max_input_tokens: int = Field(gt=0)
    input_template: str  # e.g. "header_det\n\nbody"
    params: dict[str, Any] = Field(default_factory=dict)

    def config_hash(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RetrievalRepresentation(BaseModel):
    """The representation one pinned snapshot serves; passed to every retrieval channel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: SnapshotId
    chunking_config_id: ChunkingConfigId
    embedding_config_id: EmbeddingConfigId
    embedding_dims: int = Field(gt=0)
