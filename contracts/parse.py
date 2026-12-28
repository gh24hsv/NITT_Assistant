"""Typed parse output.

A ``ParsedDocument`` is what a parser hands to persistence: ordered blocks with type,
heading level, page, bounding box and parent heading, the dependency links that packing and
chunking must not separate, and diagnostics that include every known quality limitation.
Offsets (``char_start``/``char_end``) index ``normalized_text``, the blocks' texts joined
by a blank line.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BLOCK_SEPARATOR = "\n\n"


class BlockType(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    CODE = "code"
    FORMULA = "formula"
    PICTURE = "picture"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    OTHER = "other"


DependencyKind = Literal["condition_exception", "step_list", "table_footnote"]


class ParsedBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ord: int = Field(ge=0)
    type: BlockType
    level: int | None = None  # heading depth (1 = top)
    text: str
    page: int | None = Field(default=None, ge=1)
    bbox: tuple[float, float, float, float] | None = None  # l, t, r, b in PDF points
    parent_ord: int | None = None  # nearest enclosing heading
    attrs: dict[str, Any] = Field(default_factory=dict)

    def block_hash(self) -> str:
        return hashlib.sha256(f"{self.type.value}\x00{self.text}".encode()).hexdigest()


class BlockDependency(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    block_ord: int
    depends_on_ord: int
    kind: DependencyKind


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    media_type: str
    title: str | None
    blocks: tuple[ParsedBlock, ...]
    dependencies: tuple[BlockDependency, ...] = ()
    quality: Literal["ok", "quarantined"]
    quality_reasons: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @property
    def normalized_text(self) -> str:
        return BLOCK_SEPARATOR.join(b.text for b in self.blocks)

    def norm_hash(self) -> str:
        return hashlib.sha256(self.normalized_text.encode("utf-8")).hexdigest()

    def offsets(self) -> list[tuple[int, int]]:
        spans, pos = [], 0
        for block in self.blocks:
            spans.append((pos, pos + len(block.text)))
            pos += len(block.text) + len(BLOCK_SEPARATOR)
        return spans

    @model_validator(mode="after")
    def _consistent(self) -> ParsedDocument:
        ords = [b.ord for b in self.blocks]
        if ords != list(range(len(ords))):
            raise ValueError("block ords must be 0..n-1 in order")
        for b in self.blocks:
            if b.parent_ord is not None and not 0 <= b.parent_ord < b.ord:
                raise ValueError(f"block {b.ord}: parent must precede it")
        for d in self.dependencies:
            if d.block_ord == d.depends_on_ord or not (
                0 <= d.block_ord < len(ords) and 0 <= d.depends_on_ord < len(ords)
            ):
                raise ValueError(f"bad dependency {d}")
        if (self.quality == "quarantined") != bool(self.quality_reasons):
            raise ValueError("quarantined exactly when quality reasons are given")
        return self
