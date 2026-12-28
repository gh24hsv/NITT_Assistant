"""Deterministic query contract and the planner-invocation policy.

``rule_contract`` turns the deterministic understanding of a question into a
``QueryContract`` without any model call. It recognises explicit comparisons ("compare A
and B", "difference between A and B", "A vs B") and multi-part questions ("what is A and
how do I B?"), and splits them into evidence groups quoted from the question. It is the
contract used for every simple question and the fallback whenever the semantic planner is
unavailable or its output is rejected.

``planner_reason`` is the explicit invocation policy: the semantic planner is called only
for questions whose execution strategy the rules may get wrong (comparisons, several parts,
several constraints, long questions), never for navigation, high-risk questions (they
abstain either way) or short single questions.
"""

from __future__ import annotations

import re

from contracts.query import (
    Ambiguity,
    Capability,
    Constraint,
    EvidenceGroup,
    Goal,
    OutputType,
    QueryContract,
)
from core.planner.constraints import extract_constraints, scoped_to
from core.planner.understand import Understanding

_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:can you\s+)?(?:tell me\s+)?(?:what (?:is|are) the\s+)?", re.I
)
_COMPARE_PATTERNS = (
    re.compile(
        r"\bdifferences?\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)(?:\s+(?P<asp>(?:on|in|regarding|about|for)\s+.+))?$",
        re.I,
    ),
    re.compile(
        r"\bhow\s+(?:does|do|is|are)\s+(?P<a>.+?)\s+(?:differ|different)\s+from\s+(?P<b>.+?)(?:\s+(?P<asp>(?:on|in|regarding|about)\s+.+))?$",
        re.I,
    ),
    re.compile(
        r"\bcompare\s+(?:the\s+)?(?:(?P<pre>[\w .()/-]+?)\s+of\s+)?(?P<a>.+?)"
        r"\s+(?:and|with|to|vs\.?|versus)\s+(?P<b>.+?)"
        r"(?:\s+(?P<asp>(?:on|in|regarding|about)\s+.+))?$",
        re.I,
    ),
    re.compile(
        r"^(?P<a>.+?)\s+(?:vs\.?|versus|compared\s+(?:to|with))\s+(?P<b>.+?)(?:\s+(?P<asp>(?:on|in|regarding|about)\s+.+))?$",
        re.I,
    ),
)
_PART_SPLIT = re.compile(
    r"\?\s+(?=\S)|\s+and\s+(?=(?:what|how|who|where|which|is|are|can|does|do)\b)"
    r"|;\s+(?=\S)",
    re.I,
)
# Only unmistakable references to an earlier turn: a question that starts by continuing one
# ("and for ...", "what about ..."), or ends on a bare pronoun object ("when is it due?").
_CONTEXT_FRAGMENT = re.compile(
    r"^\s*(?:and|but|also|what about|how about|same for)\b"
    r"|\b(?:is|are|was|were)\s+(?:it|that|this|they|those)\s+(?:due|open|closed|available|"
    r"valid|applicable|mandatory|required)\s*\??\s*$"
    r"|\b(?:for|about|of|on|submit|fill|pay|apply for)\s+(?:that|it|those|them|these)\s*\??\s*$"
    r"|\b(?:the\s+)?(?:pg|ug|other|previous|same)\s+ones?\b",
    re.I,
)
_ENUMERATE = re.compile(r"\b(?:list (?:of |all )?|all (?:the )?|every |which (?:are the )?)", re.I)
_COMPARE_WORDS = re.compile(r"\b(?:compare|comparison|difference|differ|versus|vs\.?)\b", re.I)
# Comparatives the rules cannot split ("stricter than", "more ... than"): planner only.
_COMPARATIVE = re.compile(r"\b(?:\w+er|more\s+\w+|less\s+\w+)\s+than\b", re.I)


def _clean(span: str) -> str:
    return span.strip(" ,.?!;:").removeprefix("the ").removeprefix("The ").strip()


_SENTENCE = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")


def _comparison(question: str) -> tuple[list[str], str] | None:
    """The compared items and the shared aspect, as spans of the sentence that asks for
    the comparison (other sentences never become part of a compared item)."""
    sentences = [s for s in _SENTENCE.split(question.strip()) if _COMPARE_WORDS.search(s)]
    if not sentences:
        return None
    text = sentences[0].strip().rstrip("?.!").strip()
    for pattern in _COMPARE_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        a, b = _clean(m.group("a")), _clean(m.group("b"))
        groups = m.groupdict()
        aspect = " ".join(_clean(x) for x in (groups.get("pre"), groups.get("asp")) if x).strip()
        aspect = re.sub(r"^(?:on|in|regarding|about|for)\s+", "", aspect, flags=re.I)
        if not a or not b or a.lower() == b.lower():
            continue
        # "regulations 2014 and 2019": the second item is only a year; it names the same
        # series as the first, so it borrows the first item's words around the year
        m_year = re.fullmatch(r"(?:19|20)\d{2}(?:\s*[-/]\s*\d{2,4})?", b)
        a_year = re.search(r"(?:19|20)\d{2}(?:\s*[-/]\s*\d{2,4})?", a)
        if m_year and a_year:
            b = a[: a_year.start()] + b + a[a_year.end() :]
        return [a, b], aspect
    return None


def _parts(question: str) -> list[str]:
    pieces = [_clean(p) for p in _PART_SPLIT.split(question) if _clean(p)]
    return [p for p in pieces if len(p.split()) >= 3] if len(pieces) > 1 else []


def _group_query(label: str, aspect: str) -> str:
    return label if not aspect or aspect.lower() in label.lower() else f"{label} {aspect}"


def _scoped(constraints: tuple[Constraint, ...], label: str) -> tuple[Constraint, ...]:
    return tuple(c for c in constraints if scoped_to(c, label))


def _base(u: Understanding) -> tuple[Goal, OutputType, tuple[Capability, ...]]:
    if u.navigational:
        return Goal.NAVIGATE, OutputType.LINK, (Capability.LINK,)
    if u.risk.risk.value == "high":
        cats = set(u.risk.categories)
        if "eligibility" in cats:
            return Goal.ELIGIBILITY, OutputType.YES_NO, (Capability.RULE, Capability.FACT)
        if cats == {"portal_or_link"}:
            return Goal.NAVIGATE, OutputType.LINK, (Capability.LINK, Capability.FACT)
        if "office_holder_or_contact" in cats:
            return Goal.LOOKUP, OutputType.VALUE, (Capability.TRAVERSE, Capability.FACT)
        return Goal.LOOKUP, OutputType.VALUE, (Capability.FACT, Capability.TEMPORAL_RESOLUTION)
    if _ENUMERATE.search(u.search_query):
        return Goal.ENUMERATE, OutputType.LIST, (Capability.ENUMERATE,)
    if u.procedural:
        return Goal.PROCEDURE, OutputType.STEPS, (Capability.TEXT,)
    return Goal.EXPLAIN, OutputType.EXPLANATION, (Capability.TEXT,)


def rule_contract(u: Understanding) -> QueryContract:
    """The deterministic contract for a question (never calls a model)."""
    q = u.search_query or u.question
    constraints = extract_constraints(q)
    goal, output, caps = _base(u)
    groups: list[EvidenceGroup] = []
    ambiguities: list[Ambiguity] = []
    comparison = None if u.navigational else _comparison(q)
    parts = [] if (comparison or u.navigational or u.risk.risk.value == "high") else _parts(q)
    if comparison:
        items, aspect = comparison
        if u.risk.risk.value == "high":  # comparing fees, dates ...: verified values needed
            goal, output = Goal.COMPARE, OutputType.VALUE
            caps = (Capability.GROUPED_RETRIEVAL, Capability.FACT, Capability.COMPUTE)
        else:
            goal, output = Goal.COMPARE, OutputType.SIDE_BY_SIDE
            caps = (Capability.TEXT, Capability.GROUPED_RETRIEVAL)
        for i, label in enumerate(items[:3], 1):
            groups.append(
                EvidenceGroup(
                    group_id=f"g{i}",
                    label=label,
                    query=_group_query(label, aspect),
                    constraints=_scoped(constraints, label),
                )
            )
    elif len(parts) > 1:
        caps = (*caps, Capability.GROUPED_RETRIEVAL)
        for i, label in enumerate(parts[:3], 1):
            groups.append(
                EvidenceGroup(
                    group_id=f"g{i}",
                    label=label,
                    query=label,
                    constraints=_scoped(constraints, label),
                )
            )
    else:
        groups.append(
            EvidenceGroup(group_id="g1", label=q[:120] or "question", query=q or "question")
        )
    if _CONTEXT_FRAGMENT.search(q) and len(q.split()) <= 8:
        ambiguities.append(
            Ambiguity(
                kind="unresolved_reference",
                detail="the question refers to something said earlier",
            )
        )
    shared = tuple(c for c in constraints if not any(c in g.constraints for g in groups))
    return QueryContract(
        question=u.question,
        goal=goal,
        output_type=output,
        required_capabilities=caps,
        constraints=shared if len(groups) > 1 else constraints,
        groups=tuple(groups),
        identifiers=u.identifiers,
        ambiguities=tuple(ambiguities),
        requires_complete_results=goal in (Goal.COMPARE, Goal.ENUMERATE),
        risk="high" if u.risk.risk.value == "high" else "normal",
        risk_categories=u.risk.categories,
        origin="rules",
    )


def planner_reason(u: Understanding, contract: QueryContract) -> str | None:
    """Why the semantic planner should refine this question, or None to skip it."""
    if not u.search_query or u.navigational or contract.risk == "high":
        return None
    if contract.ambiguities:
        return None  # an unresolved reference needs the earlier turn, not a planner
    if (
        contract.goal is Goal.COMPARE
        or _COMPARE_WORDS.search(u.search_query)
        or _COMPARATIVE.search(u.search_query)
    ):
        return "comparison"
    if len(contract.groups) > 1 or u.search_query.count("?") > 1:
        return "multiple parts"
    dims = {
        c.dimension
        for c in (*contract.constraints, *(c for g in contract.groups for c in g.constraints))
    }
    if len(dims) >= 2:
        return "several constraints"
    if len(u.search_query.split()) >= 20:
        return "long question"
    return None
