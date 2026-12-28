"""Semantic query understanding with a schema-constrained model call (I8, I12, I14).

The model (``LLMRole.QUERY_CONTRACT``, ``openai/gpt-oss-20b`` by default) reads the
redacted question and returns JSON matching ``PLANNER_SCHEMA``. Its output is untrusted and
only *describes* the question; it cannot add facts or actions:

* every part, aspect and constraint must be grounded in the redacted question (a span of
  it, or made only of its words, for elided comparisons), so nothing the user did not say
  can enter retrieval, filtering or the displayed labels;
* constraint values are normalised by code (``core.planner.constraints``); a quote that
  names nothing recognisable is dropped;
* risk can only be raised: the deterministic detector is the minimum, and a question the
  model says needs an exact value becomes high risk;
* identifiers come from the deterministic extractor only;
* there are no free-text fields that reach an answer, no URLs, SQL, code or tool names.

Any failure (no model, budget, timeout, HTTP error, invalid JSON, a quote not found in the
question, an inconsistent comparison) returns the deterministic contract unchanged, with
the reason recorded. The planner makes at most one call and is never retried: the request
budget keeps its remaining calls for the answer and one repair.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from contracts.query import (
    Ambiguity,
    Capability,
    Constraint,
    Dimension,
    EvidenceGroup,
    Goal,
    OutputType,
    QueryContract,
)
from core.budget import BudgetExhaustedError, RequestBudget
from core.planner.constraints import normalise, scoped_to
from core.planner.prose import ProseUnavailableError, load_prompt

PROMPT_VERSION = "query-contract-v1"
RISK_CATEGORIES = (
    "fee",
    "deadline_or_date",
    "eligibility",
    "office_holder_or_contact",
    "portal_or_link",
)


class PlannerModel(Protocol):
    model_id: str

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        budget: RequestBudget,
        timeout_s: float,
    ) -> str: ...


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Part(_Strict):
    quote: str = Field(max_length=200)


class _ConstraintOut(_Strict):
    dimension: Dimension
    quote: str = Field(max_length=120)


class PlannerOutput(_Strict):
    """Exactly what the model may say. Validated in full before any use."""

    goal: Goal
    output_type: OutputType
    parts: list[_Part] = Field(max_length=4)
    aspect_quote: str = Field(max_length=120)
    constraints: list[_ConstraintOut] = Field(max_length=8)
    asks_for_exact_value: bool
    needs_complete_list: bool
    unresolved_reference: bool
    risk_categories: list[
        Literal[
            "fee", "deadline_or_date", "eligibility", "office_holder_or_contact", "portal_or_link"
        ]
    ] = Field(max_length=5)


def _enum(values: list[str]) -> dict[str, Any]:
    return {"type": "string", "enum": values}


PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "goal",
        "output_type",
        "parts",
        "aspect_quote",
        "constraints",
        "asks_for_exact_value",
        "needs_complete_list",
        "unresolved_reference",
        "risk_categories",
    ],
    "properties": {
        "goal": _enum([g.value for g in Goal]),
        "output_type": _enum([o.value for o in OutputType]),
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["quote"],
                "properties": {"quote": {"type": "string"}},
            },
        },
        "aspect_quote": {"type": "string"},
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["dimension", "quote"],
                "properties": {
                    "dimension": _enum([d.value for d in Dimension]),
                    "quote": {"type": "string"},
                },
            },
        },
        "asks_for_exact_value": {"type": "boolean"},
        "needs_complete_list": {"type": "boolean"},
        "unresolved_reference": {"type": "boolean"},
        "risk_categories": {"type": "array", "items": _enum(list(RISK_CATEGORIES))},
    },
}


_YEAR_DIMENSIONS = (
    Dimension.ACADEMIC_YEAR,
    Dimension.ADMISSION_BATCH,
    Dimension.PUBLICATION_YEAR,
    Dimension.DOCUMENT_EDITION,
)


class PlannerRejectedError(ValueError):
    """The model's output is not a valid description of this question."""


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


_WORD = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def _in_question(quote: str, question: str) -> bool:
    """A quote is grounded when it is a span of the question or every word of it occurs in
    the question. The second form allows elided comparisons ("regulations 2014 and 2019" ->
    "B.Tech regulations 2019") while still refusing any word the user did not write."""
    q = _norm(quote).strip(" ,.?!;:")
    if not q:
        return False
    if q in _norm(question):
        return True
    asked = set(_WORD.findall(_norm(question)))
    words = _WORD.findall(q)
    return bool(words) and all(w in asked for w in words)


_CAPABILITIES: dict[Goal, tuple[Capability, ...]] = {
    Goal.NAVIGATE: (Capability.LINK,),
    Goal.EXPLAIN: (Capability.TEXT,),
    Goal.PROCEDURE: (Capability.TEXT,),
    Goal.COMPARE: (Capability.TEXT, Capability.GROUPED_RETRIEVAL),
    Goal.LOOKUP: (Capability.FACT, Capability.TEMPORAL_RESOLUTION),
    Goal.ENUMERATE: (Capability.ENUMERATE,),
    Goal.ELIGIBILITY: (Capability.RULE, Capability.FACT),
}


def to_contract(out: PlannerOutput, rule: QueryContract) -> tuple[QueryContract, dict[str, Any]]:
    """Merge validated model output into the deterministic contract. Raises
    ``PlannerRejectedError`` when the output cannot describe this question."""
    question = rule.question
    notes: dict[str, Any] = {"dropped_constraints": 0}
    parts = [p.quote.strip(" ,.?!;:") for p in out.parts]
    if any(not _in_question(p, question) for p in parts):
        raise PlannerRejectedError("a part is not quoted from the question")
    aspect = out.aspect_quote.strip(" ,.?!;:")
    if aspect and not _in_question(aspect, question):
        raise PlannerRejectedError("the aspect is not quoted from the question")
    if out.goal is Goal.COMPARE and len(parts) < 2:
        if len(rule.groups) < 2:
            raise PlannerRejectedError("a comparison without two quoted parts")
        parts = [g.label for g in rule.groups]  # the rules found the compared items
        notes["parts_from_rules"] = True
    if len({_norm(p) for p in parts}) != len(parts):
        raise PlannerRejectedError("duplicate parts")
    if len(parts) >= 2 and any(len(_WORD.findall(_norm(p))) < 2 for p in parts):
        # "2014" alone cannot be retrieved; the rules' labels carry the shared subject
        if len(rule.groups) != len(parts):
            raise PlannerRejectedError("a part is too short to retrieve on its own")
        parts = [g.label for g in rule.groups]
        notes["parts_from_rules"] = True

    # Deterministic constraints come first and win: their dimensions come from explicit
    # patterns ("2025 batch" is a batch). The model may add constraints the rules missed,
    # but not reclassify a year the rules already placed.
    constraints: list[Constraint] = list(
        dict.fromkeys((*rule.constraints, *(c for g in rule.groups for c in g.constraints)))
    )
    years_placed = {c.value for c in constraints if c.dimension in _YEAR_DIMENSIONS}
    for c in out.constraints:
        value = normalise(c.dimension, c.quote) if _in_question(c.quote, question) else None
        if value is None:
            notes["dropped_constraints"] += 1
            continue
        if c.dimension in _YEAR_DIMENSIONS and value in years_placed:
            continue
        if all((c.dimension, value) != (k.dimension, k.value) for k in constraints):
            constraints.append(
                Constraint(dimension=c.dimension, value=value, quote=c.quote.strip())
            )
    unique = tuple({(c.dimension, c.value): c for c in constraints}.values())

    groups: list[EvidenceGroup] = []
    if len(parts) >= 2:
        for i, label in enumerate(parts[:3], 1):
            query = label if not aspect or _norm(aspect) in _norm(label) else f"{label} {aspect}"
            scoped = tuple(c for c in unique if scoped_to(c, label))
            groups.append(
                EvidenceGroup(group_id=f"g{i}", label=label, query=query, constraints=scoped)
            )
        shared = tuple(c for c in unique if not any(c in g.constraints for g in groups))
    else:
        groups = (
            [rule.groups[0]]
            if len(rule.groups) == 1
            else [EvidenceGroup(group_id="g1", label=question[:120], query=rule.groups[0].query)]
        )
        shared = unique

    categories = list(rule.risk_categories)  # the deterministic minimum
    for cat in out.risk_categories:
        if cat not in categories:
            categories.append(cat)
    goal = out.goal
    if out.asks_for_exact_value and not categories:
        categories.append("ambiguous")  # "specific figures": exact values need verification
    if goal is Goal.ELIGIBILITY and "eligibility" not in categories:
        categories.append("eligibility")
    # The navigation fast path is decided by rules alone: it needs the rule-extracted
    # link purpose, and the planner is never invoked for it.
    if goal is Goal.NAVIGATE and rule.goal is not Goal.NAVIGATE:
        goal = Goal.EXPLAIN
    output_type = out.output_type
    if goal is Goal.COMPARE:
        output_type = OutputType.VALUE if out.asks_for_exact_value else OutputType.SIDE_BY_SIDE
    capabilities = _CAPABILITIES[goal]
    if len(groups) > 1 and Capability.GROUPED_RETRIEVAL not in capabilities:
        capabilities = (*capabilities, Capability.GROUPED_RETRIEVAL)
    if out.asks_for_exact_value and Capability.FACT not in capabilities:
        capabilities = (*capabilities, Capability.FACT)
    ambiguities = list(rule.ambiguities)
    if out.unresolved_reference and not ambiguities:
        ambiguities.append(
            Ambiguity(
                kind="unresolved_reference", detail="the question refers to something said earlier"
            )
        )
    contract = QueryContract(
        question=question,
        goal=goal,
        output_type=output_type,
        required_capabilities=capabilities,
        constraints=shared,
        groups=tuple(groups),
        identifiers=rule.identifiers,
        ambiguities=tuple(ambiguities),
        requires_complete_results=out.needs_complete_list or goal is Goal.COMPARE,
        risk="high" if categories else "normal",
        risk_categories=tuple(categories),
        origin="semantic",
    )
    return contract, notes


@dataclass
class SemanticResult:
    contract: QueryContract
    status: str  # used, rejected, invalid_json, unavailable, timeout, skipped
    detail: str = ""
    ms: float = 0.0
    tokens: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def semantic_contract(
    rule: QueryContract,
    model: PlannerModel,
    budget: RequestBudget,
    timeout_s: float,
) -> SemanticResult:
    """Refine ``rule`` with one model call; on any failure return ``rule`` unchanged."""
    prompt = load_prompt(PROMPT_VERSION)
    started = time.perf_counter()
    tokens_before = budget.tokens_used

    def done(
        contract: QueryContract, status: str, detail: str = "", **notes: Any
    ) -> SemanticResult:
        return SemanticResult(
            contract=contract,
            status=status,
            detail=detail,
            ms=round((time.perf_counter() - started) * 1000, 1),
            tokens=budget.tokens_used - tokens_before,
            notes=notes,
        )

    user = prompt.user_template.format(question=rule.question)
    try:
        raw = model.complete_json(prompt.system, user, PLANNER_SCHEMA, budget, timeout_s)
    except (ProseUnavailableError, BudgetExhaustedError) as exc:
        status = (
            "timeout" if "timed out" in str(exc).lower() or "Timeout" in str(exc) else "unavailable"
        )
        return done(rule, status, f"{type(exc).__name__}: {exc}")
    match = _JSON.search(raw or "")
    try:
        data = json.loads(match.group(0) if match else raw)
        out = PlannerOutput.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        return done(rule, "invalid_json", type(exc).__name__)
    try:
        contract, notes = to_contract(out, rule)
    except (PlannerRejectedError, ValidationError) as exc:
        return done(rule, "rejected", str(exc).splitlines()[0][:160])
    return done(contract, "used", **notes)
