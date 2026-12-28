"""Query contract and execution plan (I5, I8, I12).

``QueryContract`` is what the engine knows about a question's information needs. It is built
deterministically from rules (``core.planner.understand``) and, for complex questions,
refined by a schema-constrained model call (``core.planner.semantic``) whose output is
untrusted: every constraint and evidence group must quote the redacted question verbatim,
risk can only be raised, and identifiers come from the deterministic extractor alone.

``Plan`` is compiled from the contract by code (``core.planner.compiler``), never by the
model: a template, a bounded, acyclic list of registered operator steps, and the
verification and fallback each template requires.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Goal(StrEnum):
    NAVIGATE = "navigate"  # a page or document to open
    EXPLAIN = "explain"  # what something is, what it covers, who handles it
    PROCEDURE = "procedure"  # how to do something: steps
    COMPARE = "compare"  # two or more things side by side
    LOOKUP = "lookup"  # one exact value (fee, date, number, contact)
    ENUMERATE = "enumerate"  # a complete list
    ELIGIBILITY = "eligibility"  # whether someone qualifies


class OutputType(StrEnum):
    LINK = "link"
    EXPLANATION = "explanation"
    STEPS = "steps"
    SIDE_BY_SIDE = "side_by_side"
    VALUE = "value"  # an exact amount, date, number or contact detail
    LIST = "list"
    YES_NO = "yes_no"


class Capability(StrEnum):
    """What executing a question needs. Only some are implemented (``core.planner.compiler``)."""

    TEXT = "text"  # verbatim or verified-prose answers from retrieved passages
    LINK = "link"  # snapshot documents matching a purpose
    GROUPED_RETRIEVAL = "grouped_retrieval"  # separate evidence per part or compared item
    FACT = "fact"  # verified structured values with applicability
    TABLE = "table"  # cell-level table lookup
    COMPUTE = "compute"  # arithmetic or date differences over verified values
    RULE = "rule"  # evaluating eligibility rules against a profile
    ENUMERATE = "enumerate"  # complete catalogues with coverage
    TRAVERSE = "traverse"  # entity relations (office -> holder -> contact)
    TEMPORAL_RESOLUTION = "temporal_resolution"  # which version applies at a time


class Dimension(StrEnum):
    """Institutional constraints that change what evidence answers the question. Each one is
    checked against the evidence by ``core.planner.sufficiency``."""

    PROGRAMME = "programme"  # B.Tech, M.Tech, MBA, Ph.D, MS (by research) ...
    DEPARTMENT = "department"
    ACADEMIC_YEAR = "academic_year"  # 2025-26
    ADMISSION_BATCH = "admission_batch"  # students admitted in 2025
    PUBLICATION_YEAR = "publication_year"  # a circular or regulation issued in a year
    DOCUMENT_EDITION = "document_edition"  # a version of a series: "B.Tech regulations 2019"
    SEMESTER = "semester"
    STUDENT_CATEGORY = "student_category"  # SC/ST, international, DASA, hosteller ...
    OFFICE = "office"  # an institutional office or section


class ConstraintSource(StrEnum):
    EXPLICIT = "explicit"  # quoted from the question; may restrict or prefer evidence
    INFERRED = "inferred"  # never a filter, never shown as the user's condition


class Constraint(_Frozen):
    dimension: Dimension
    value: str = Field(min_length=1, max_length=80)  # normalised, e.g. "2025-26", "B.Tech"
    quote: str = Field(min_length=1, max_length=120)  # verbatim span of the redacted question
    source: ConstraintSource = ConstraintSource.EXPLICIT


class EvidenceGroup(_Frozen):
    """One separately retrieved and separately judged part of the question."""

    group_id: str = Field(pattern=r"^g[1-9]$")
    label: str = Field(min_length=1, max_length=120)  # verbatim span of the redacted question
    query: str = Field(min_length=1, max_length=300)  # retrieval text, built from the question
    constraints: tuple[Constraint, ...] = ()
    required: bool = True  # an answer without this group is incomplete


class Ambiguity(_Frozen):
    kind: Literal["unresolved_reference", "missing_constraint"]
    detail: str = Field(max_length=160)


class QueryContract(_Frozen):
    question: str  # redacted
    goal: Goal
    output_type: OutputType
    required_capabilities: tuple[Capability, ...]
    constraints: tuple[Constraint, ...] = ()  # apply to every group
    groups: tuple[EvidenceGroup, ...] = Field(min_length=1, max_length=4)
    identifiers: tuple[str, ...] = ()  # from the deterministic extractor only
    ambiguities: tuple[Ambiguity, ...] = ()
    requires_complete_results: bool = False
    risk: Literal["high", "normal"]
    risk_categories: tuple[str, ...] = ()
    origin: Literal["rules", "semantic"] = "rules"

    @model_validator(mode="after")
    def _consistent(self) -> QueryContract:
        ids = [g.group_id for g in self.groups]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence group ids must be unique")
        if self.goal is Goal.COMPARE and len(self.groups) < 2:
            raise ValueError("a comparison needs at least two evidence groups")
        if (self.risk == "high") != bool(self.risk_categories):
            raise ValueError("high risk exactly when risk categories are named")
        return self

    @property
    def explicit_constraints(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.source is ConstraintSource.EXPLICIT)


# --- plans -----------------------------------------------------------------------------


class Template(StrEnum):
    T_LINK = "T-LINK"
    T_TEXT = "T-TEXT"
    T_PROCEDURE = "T-PROCEDURE"
    T_COMPARE = "T-COMPARE"
    T_FACT = "T-FACT"
    T_TABLE = "T-TABLE"
    T_ENUM = "T-ENUM"
    T_ELIG = "T-ELIG"
    T_HOP = "T-HOP"


class PlanStep(_Frozen):
    step_id: str = Field(pattern=r"^s[0-9]{1,2}$")
    operator: Literal["get_link", "search_text", "extract", "compose"]
    group_id: str | None = None
    depends_on: tuple[str, ...] = ()


class Plan(_Frozen):
    template: Template  # what the question needs
    executed_template: Template  # what runs (differs when a capability is missing)
    steps: tuple[PlanStep, ...] = Field(min_length=1)
    groups: tuple[EvidenceGroup, ...]
    max_retrievals: int = Field(ge=0, le=8)  # including the bounded corrective retrievals
    prose_allowed: bool
    unsupported: tuple[Capability, ...] = ()  # capabilities the question needs but lack here
    outcome: Literal["execute", "abstain", "clarify"] = "execute"
    notes: tuple[str, ...] = ()  # fixed server wording about substitutions

    @model_validator(mode="after")
    def _acyclic(self) -> Plan:
        known: set[str] = set()
        for step in self.steps:  # steps are stored in a valid execution order
            missing = set(step.depends_on) - known
            if missing:
                raise ValueError(f"step {step.step_id} depends on unknown or later {missing}")
            if step.step_id in known:
                raise ValueError(f"duplicate step {step.step_id}")
            known.add(step.step_id)
        group_ids = {g.group_id for g in self.groups}
        if any(s.group_id is not None and s.group_id not in group_ids for s in self.steps):
            raise ValueError("a step names an unknown evidence group")
        retrievals = sum(s.operator in ("search_text", "get_link") for s in self.steps)
        if retrievals > self.max_retrievals:
            raise ValueError("plan exceeds its retrieval bound")
        return self
