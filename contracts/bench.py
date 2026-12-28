"""Benchmark item schema for manually annotated evaluation data.

One JSONL line per item. Drafts (``provenance = unvalidated_draft``, i.e. drafted with an AI
coding assistant, or unverified real queries) live outside ``eval/bench/`` and never count
as gold. An item is gold only when a person has verified it (``verified_by`` set);
``eval/bench/`` accepts gold items only.

Splits are assigned by group (document family, version chain, question template, dialogue),
never at random, so tuning on ``dev`` cannot leak into ``test``.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.evidence import AnswerState, EvidenceAnchor


class QueryType(StrEnum):
    TEXT = "text"  # explanatory, normal-risk prose
    PROCEDURE = "procedure"
    TEMPORAL = "temporal"  # "current", "as of", "what changed", version-sensitive
    TABLE = "table"
    NAVIGATIONAL = "navigational"  # where is X / link to X
    UNANSWERABLE = "unanswerable"  # not in the indexed corpus; correct behaviour is abstention


class Split(StrEnum):
    DEV = "dev"  # implementation and tuning
    TEST = "test"  # held out; scored, never tuned on
    UNASSIGNED = "unassigned"  # drafts before grouping


class Provenance(StrEnum):
    REAL_QUERY = "real_query"  # asked by a real user, redacted
    UNVALIDATED_DRAFT = "unvalidated_draft"  # drafted with an AI coding assistant


class AnswerValue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["text", "money", "date", "number", "url", "contact", "list", "none"]
    value: str  # normalised textual form; typed comparison is done by the scorer
    unit: str | None = None


class BenchItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str = Field(pattern=r"^nqa-[0-9]{4}$")
    question: str = Field(min_length=5)
    query_type: QueryType
    risk: Literal["high", "normal"]
    # False for high-risk classes the system does not answer yet: scored as correct abstention.
    currently_supported: bool
    answers: tuple[AnswerValue, ...]
    evidence: tuple[EvidenceAnchor, ...]
    expected_answer_state: AnswerState | None = None
    time_kind: Literal["now", "at", "range", "published_by", "known_by", "none"] = "none"
    time_value: str | None = None
    as_of: date | None = None  # date the gold was verified against the live site
    document_family: str | None = None
    version_chain: str | None = None
    template_id: str | None = None
    split_group: str  # grouping key for the split (family, chain, template or dialogue)
    split: Split = Split.UNASSIGNED
    provenance: Provenance
    verified_by: str | None = None  # the verifier's initials; never set automatically
    notes: str = ""

    @property
    def is_gold(self) -> bool:
        return self.verified_by is not None

    @model_validator(mode="after")
    def _consistent(self) -> BenchItem:
        unanswerable = self.query_type is QueryType.UNANSWERABLE
        if unanswerable != (not self.evidence):
            raise ValueError("unanswerable items have no evidence; all others need anchors")
        if unanswerable and any(a.kind != "none" for a in self.answers):
            raise ValueError("unanswerable items carry no answer values")
        if not unanswerable and not self.answers:
            raise ValueError("answerable items need at least one answer value")
        if self.risk == "high" and self.currently_supported:
            raise ValueError("high-risk queries are answered by abstention")
        if self.time_kind != "none" and self.time_value is None and self.time_kind != "now":
            raise ValueError("time_value is required for this time_kind")
        if self.split is not Split.UNASSIGNED and not self.is_gold:
            raise ValueError("only verified items are assigned to dev or test")
        return self


def assert_gold_file(items: list[BenchItem]) -> None:
    """Checks for files under eval/bench/: verified items only, unique ids, group-pure splits."""
    ids = [i.item_id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item ids")
    unverified = [i.item_id for i in items if not i.is_gold]
    if unverified:
        raise ValueError(f"unverified items cannot be gold: {unverified[:5]}")
    split_of: dict[str, Split] = {}
    for item in items:
        if split_of.setdefault(item.split_group, item.split) is not item.split:
            raise ValueError(f"group {item.split_group!r} spans dev and test")
