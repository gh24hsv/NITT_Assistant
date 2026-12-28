"""Evidence and operator result contracts.

* ``EvidenceAnchor`` is source-independent: ``(canonical_url, raw_sha256, locator)``. It
  never contains database ids, so gold annotations survive re-parsing and re-chunking.
* ``EvidenceItem`` is what every operator returns: one piece of evidence from one pinned
  snapshot, with its ``answer_state`` fixed before ranking (I5) and the citation fields the
  server renders (the LLM never writes them, I8).
* ``OperatorResult`` wraps the items with the snapshot id and an explicit status, so "found
  nothing in what is indexed" (I11) is distinguishable from an error.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.ids import ChunkId, DocVersionId, ParseRevisionId, SnapshotId

SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
EVIDENCE_ID = re.compile(r"^(chunk|block|cell):[1-9][0-9]*$")


class AnswerState(StrEnum):
    """Applicability of evidence to the question. The worst state across the checks wins."""

    APPLICABLE = "applicable"
    UNKNOWN = "unknown"
    INAPPLICABLE = "inapplicable"

    @property
    def retrieval_eligible(self) -> bool:
        return self is not AnswerState.INAPPLICABLE

    @staticmethod
    def worst(states: list[AnswerState]) -> AnswerState:
        order = (AnswerState.APPLICABLE, AnswerState.UNKNOWN, AnswerState.INAPPLICABLE)
        return max(states, key=order.index, default=AnswerState.APPLICABLE)


# --- source-independent anchors (benchmark gold) -------------------------------------


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PdfQuoteLocator(_Frozen):
    kind: Literal["pdf_quote"] = "pdf_quote"
    page: int = Field(ge=1)
    quote: str = Field(min_length=8)  # verbatim from the page


class HtmlQuoteLocator(_Frozen):
    kind: Literal["html_quote"] = "html_quote"
    quote: str = Field(min_length=8)
    dom_path_hint: str | None = None  # e.g. "main table[2] tr[3]"; a hint, never required


class TableCellLocator(_Frozen):
    kind: Literal["table_cell"] = "table_cell"
    page: int | None = Field(default=None, ge=1)  # PDF tables
    table_caption: str  # caption or the nearest heading
    row_labels: tuple[str, ...] = Field(min_length=1)  # outermost header first
    column_labels: tuple[str, ...] = Field(min_length=1)


Locator = Annotated[
    PdfQuoteLocator | HtmlQuoteLocator | TableCellLocator, Field(discriminator="kind")
]


class EvidenceAnchor(_Frozen):
    canonical_url: str = Field(pattern=r"^https?://")
    raw_sha256: SHA256
    locator: Locator


# --- runtime evidence ---------------------------------------------------------------


class Citation(_Frozen):
    """Server-resolved citation fields. Rendered by code, never by the LLM."""

    canonical_url: str
    raw_sha256: SHA256
    doc_version_id: DocVersionId
    title: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    first_observed_at: datetime  # when the system first fetched these bytes
    effective_date: datetime | None = None  # unknown until metadata extraction states it

    @model_validator(mode="after")
    def _pages_and_time(self) -> Citation:
        if self.first_observed_at.tzinfo is None:
            raise ValueError("first_observed_at must be timezone-aware")
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end are set together")
        if (
            self.page_start is not None
            and self.page_end is not None
            and (self.page_end < self.page_start)
        ):
            raise ValueError("page_end < page_start")
        return self


class ChannelScore(_Frozen):
    channel: Literal["fts", "identifier", "dense", "rrf", "rerank", "link"]
    rank: int = Field(ge=1)
    score: float


class EvidenceItem(_Frozen):
    evidence_id: str  # "chunk:<id>" / "block:<id>" / "cell:<id>"
    snapshot_id: SnapshotId
    chunk_id: ChunkId | None
    parse_revision_id: ParseRevisionId
    block_ids: tuple[int, ...] = Field(min_length=1)
    header: str
    text: str
    citation: Citation
    answer_state: AnswerState
    unresolved_conditions: tuple[str, ...] = ()
    scores: tuple[ChannelScore, ...] = ()

    @property
    def retrieval_eligible(self) -> bool:
        return self.answer_state.retrieval_eligible

    @model_validator(mode="after")
    def _consistent(self) -> EvidenceItem:
        if not EVIDENCE_ID.match(self.evidence_id):
            raise ValueError(f"malformed evidence id {self.evidence_id!r}")
        if self.evidence_id.startswith("chunk:") and (
            self.chunk_id is None or self.evidence_id != f"chunk:{self.chunk_id}"
        ):
            raise ValueError("chunk evidence id must match chunk_id")
        if self.answer_state is AnswerState.UNKNOWN and not self.unresolved_conditions:
            raise ValueError("unknown applicability must name its unresolved conditions")
        return self


class OperatorStatus(StrEnum):
    OK = "ok"  # one or more eligible items
    NOT_FOUND = "not_found"  # nothing found in what is indexed (I11 wording downstream)
    ERROR = "error"  # the operator failed; never reported as "not found"


class OperatorResult(_Frozen):
    operator: str
    snapshot_id: SnapshotId
    status: OperatorStatus
    items: tuple[EvidenceItem, ...] = ()
    error: str | None = None
    diagnostics: dict[str, float | int | str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _status_matches_items(self) -> OperatorResult:
        if any(item.snapshot_id != self.snapshot_id for item in self.items):
            raise ValueError("I2: every item must come from the result's snapshot")
        if any(not item.retrieval_eligible for item in self.items):
            raise ValueError("I5: operators return eligible evidence only")
        if (self.status is OperatorStatus.OK) != bool(self.items):
            raise ValueError("status ok exactly when items are present")
        if (self.status is OperatorStatus.ERROR) != (self.error is not None):
            raise ValueError("error is set exactly when status is error")
        return self
