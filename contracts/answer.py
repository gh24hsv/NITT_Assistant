"""Answer contracts returned by the online engine (I8-I11).

An ``Answer`` is built only from verified material:

* ``prose`` sections are LLM wording that passed the lint, provenance and claim checks;
* ``excerpt`` sections are verbatim spans of retrieved evidence, with high-risk values
  (amounts, dates, contacts) withheld;
* ``link`` sections point at documents held in the pinned snapshot;
* ``notice`` sections are fixed server wording (abstention, applicability caveats).

Every section cites sources by marker; ``sources`` are resolved by the server from
evidence ids (the LLM never writes a URL, page number or citation).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.ids import DocVersionId, SnapshotId


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Route(StrEnum):
    """Which execution path produced the answer."""

    NAVIGATE = "navigate"  # T-LINK: documents in the snapshot matching a navigational ask
    TEXT_GENERATED = "text_generated"  # T-TEXT with verified LLM prose
    TEXT_EXTRACTIVE = "text_extractive"  # T-TEXT, verbatim evidence spans (no LLM prose)
    ABSTAIN_HIGH_RISK = "abstain_high_risk"  # high-risk ask without verified structured facts
    INSUFFICIENT = "insufficient_evidence"  # nothing sufficiently relevant in what is indexed
    ERROR = "error"


class SourceRef(_Frozen):
    marker: int = Field(ge=1)
    title: str | None
    label: str  # title, or the file name from the URL when the document has no title
    url: str
    page_start: int | None = None
    page_end: int | None = None
    doc_version_id: DocVersionId
    raw_sha256: str
    first_observed_at: datetime
    evidence_ids: tuple[str, ...]
    # Years named in the title, URL or chunk header; a hint, NOT an effective date.
    years_mentioned: tuple[str, ...] = ()


class Section(_Frozen):
    kind: Literal["prose", "excerpt", "link", "notice"]
    text: str
    cites: tuple[int, ...] = ()
    heading: str | None = None  # the excerpt's heading path in its source
    group: str | None = None  # evidence group (compared item or part) the section belongs to


class Answer(_Frozen):
    route: Route
    snapshot_id: SnapshotId | None
    question_redacted: str
    sections: tuple[Section, ...]
    sources: tuple[SourceRef, ...] = ()
    risk_categories: tuple[str, ...] = ()
    explicit_years: tuple[str, ...] = ()
    trace: dict[str, object] = Field(default_factory=dict)
