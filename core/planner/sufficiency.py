"""Deterministic evidence sufficiency per evidence group (I5, I10, I11).

A group is judged on what was actually selected for it, not on similarity scores alone:

* ``missing``: nothing relevant was found (no eligible evidence, the best dense cosine is
  below the gate, or no sentence covers enough of the group's terms), or an identifier
  the question names appears in none of the evidence;
* ``constraints_unconfirmed``: evidence was found, but it does not state one or more of the
  question's explicit constraints (programme, year, batch ...). The answer says so instead
  of presenting the evidence as applying;
* ``established``: relevant evidence that states every explicit constraint.

"Established" means the passages are relevant and name the stated conditions. It does not
mean they are verified to apply (effective dates are not extracted), and it never makes a
high-risk value answerable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from contracts.evidence import EvidenceItem
from contracts.query import Constraint, EvidenceGroup
from core.extract import Extraction
from core.identifiers import extract_identifiers
from core.planner.constraints import evidence_states


@dataclass
class GroupCoverage:
    group_id: str
    label: str
    status: Literal["established", "constraints_unconfirmed", "missing"]
    reasons: list[str] = field(default_factory=list)
    unconfirmed: list[Constraint] = field(default_factory=list)
    attempts: int = 1

    def summary(self) -> dict[str, object]:
        return {
            "group": self.group_id,
            "status": self.status,
            "reasons": self.reasons,
            "unconfirmed": [f"{c.dimension.value}={c.value}" for c in self.unconfirmed],
            "attempts": self.attempts,
        }


def assess_group(
    group: EvidenceGroup,
    shared: tuple[Constraint, ...],
    identifiers: tuple[str, ...],
    items: list[EvidenceItem],
    extraction: Extraction,
    top_dense: float | None,
    min_dense: float,
) -> GroupCoverage:
    coverage = GroupCoverage(group.group_id, group.label, "established")
    if not items:
        coverage.status, coverage.reasons = "missing", ["no eligible evidence"]
        return coverage
    if top_dense is None or top_dense < min_dense:
        coverage.reasons.append("best passage below the relevance gate")
    if not extraction.excerpts:
        coverage.reasons.append("no sentence covers the question's terms")
    # only identifiers this group's own query names (a single-group query is the question)
    in_query = set(extract_identifiers(group.query))
    wanted_ids = [i for i in identifiers if i in in_query]
    if wanted_ids:
        found = {i for it in items for i in extract_identifiers(f"{it.header} {it.text}")}
        if not set(wanted_ids) & found:
            coverage.reasons.append("the identifier is not in the evidence")
    if coverage.reasons:
        coverage.status = "missing"
        return coverage
    used = {e.evidence_id for e in extraction.excerpts}
    selected = [it for it in items if it.evidence_id in used] or items[:1]
    for constraint in (*shared, *group.constraints):
        if not any(
            evidence_states(
                constraint, it.citation.title or "", it.citation.canonical_url, it.header, it.text
            )
            for it in selected
        ):
            coverage.unconfirmed.append(constraint)
    if coverage.unconfirmed:
        coverage.status = "constraints_unconfirmed"
    return coverage
