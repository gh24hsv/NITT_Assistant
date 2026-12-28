"""Typed identifiers, so that one kind of id cannot be passed where another is expected."""

from typing import NewType

SnapshotId = NewType("SnapshotId", int)
DocVersionId = NewType("DocVersionId", int)
ParseRevisionId = NewType("ParseRevisionId", int)
ChunkingConfigId = NewType("ChunkingConfigId", int)
ChunkId = NewType("ChunkId", int)
EmbeddingConfigId = NewType("EmbeddingConfigId", int)
