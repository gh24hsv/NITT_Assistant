"""Deterministic plan compiler: query contract -> bounded, typed plan (I5, I10, I12).

The compiler, never the model, chooses the template, the registered operators, their order
and dependencies, the retrieval bound, whether LLM prose is allowed, and what happens when
a required capability is missing. All nine templates of the design are recognised; only
those whose capabilities exist here are executed:

| Template | Needs | Here |
| --- | --- | --- |
| T-LINK | link | executed (``get_link``) |
| T-TEXT | text | executed (``search_text``; grouped when the question has parts) |
| T-PROCEDURE | text | executed (``search_text``; whole step lists) |
| T-COMPARE | grouped retrieval, text | executed for normal-risk, non-numeric comparisons |
| T-FACT | verified facts | not built: high risk abstains; a normal-risk lookup runs as T-TEXT |
| T-TABLE | table cells | not built: abstain with document links per group |
| T-ELIG | eligibility rules | not built: abstain with document links per group |
| T-ENUM | complete catalogues | not built: excerpts, marked as possibly incomplete |
| T-HOP | entity relations | not built: abstain with document links per group |

A high-risk contract always abstains: no template that answers fees, dates, eligibility or
contacts from verified records exists yet, and the planner cannot lower risk. Comparing
values (fees across years, deadlines) is abstention with links for each compared item, so
the user can open both documents; it is never a computed difference.
"""

from __future__ import annotations

from contracts.query import (
    Capability,
    Goal,
    OutputType,
    Plan,
    PlanStep,
    QueryContract,
    Template,
)

IMPLEMENTED = frozenset({Capability.TEXT, Capability.LINK, Capability.GROUPED_RETRIEVAL})
CORRECTIVE_RETRIEVALS_PER_GROUP = 1

ENUM_NOTE = (
    "A complete list cannot be guaranteed: these are the matching passages in the indexed"
    " documents, not a verified catalogue."
)
HOP_NOTE = "Linked records (who holds an office, their contact details) are not verified yet."


def select_template(contract: QueryContract) -> Template:
    goal = contract.goal
    if goal is Goal.NAVIGATE:
        return Template.T_LINK
    if goal is Goal.COMPARE:
        return Template.T_COMPARE
    if goal is Goal.PROCEDURE:
        return Template.T_PROCEDURE
    if goal is Goal.ENUMERATE:
        return Template.T_ENUM
    if goal is Goal.ELIGIBILITY:
        return Template.T_ELIG
    if goal is Goal.LOOKUP:
        if "office_holder_or_contact" in contract.risk_categories:
            return Template.T_HOP
        cats = contract.risk_categories
        if (
            contract.output_type is OutputType.VALUE
            and "fee" in cats
            and "deadline_or_date" not in cats
        ):
            return Template.T_TABLE
        return Template.T_FACT
    return Template.T_TEXT


def _retrieval_steps(contract: QueryContract) -> tuple[PlanStep, ...]:
    steps: list[PlanStep] = []
    extracts: list[str] = []
    for group in contract.groups:
        search = f"s{len(steps) + 1}"
        steps.append(PlanStep(step_id=search, operator="search_text", group_id=group.group_id))
        extract = f"s{len(steps) + 1}"
        steps.append(
            PlanStep(
                step_id=extract, operator="extract", group_id=group.group_id, depends_on=(search,)
            )
        )
        extracts.append(extract)
    steps.append(
        PlanStep(step_id=f"s{len(steps) + 1}", operator="compose", depends_on=tuple(extracts))
    )
    return tuple(steps)


def compile_plan(contract: QueryContract) -> Plan:
    template = select_template(contract)
    unsupported = tuple(c for c in contract.required_capabilities if c not in IMPLEMENTED)
    groups = contract.groups
    n = len(groups)
    retrieval_bound = n * (1 + CORRECTIVE_RETRIEVALS_PER_GROUP)

    if contract.ambiguities:
        return Plan(
            template=template,
            executed_template=template,
            steps=(PlanStep(step_id="s1", operator="compose"),),
            groups=groups,
            max_retrievals=0,
            prose_allowed=False,
            unsupported=unsupported,
            outcome="clarify",
        )
    needs_values = template is Template.T_COMPARE and contract.output_type is OutputType.VALUE
    if (
        (contract.risk == "high" and template is not Template.T_LINK)
        or needs_values
        or (template in (Template.T_TABLE, Template.T_ELIG, Template.T_HOP))
    ):
        # No verified values, rules or relations exist yet: abstain, with links to the
        # closest documents for each evidence group (one search per group, no prose).
        steps = [
            PlanStep(step_id=f"s{i}", operator="search_text", group_id=g.group_id)
            for i, g in enumerate(groups, 1)
        ]
        steps.append(
            PlanStep(
                step_id=f"s{len(steps) + 1}",
                operator="compose",
                depends_on=tuple(s.step_id for s in steps),
            )
        )
        missing = tuple(c for c in (Capability.FACT, Capability.COMPUTE) if needs_values)
        return Plan(
            template=template,
            executed_template=Template.T_LINK,
            steps=tuple(steps),
            groups=groups,
            max_retrievals=len(groups),
            prose_allowed=False,
            unsupported=tuple(dict.fromkeys((*unsupported, *missing))),
            outcome="abstain",
            notes=(HOP_NOTE,) if template is Template.T_HOP else (),
        )
    if template is Template.T_LINK:
        return Plan(
            template=template,
            executed_template=template,
            steps=(
                PlanStep(step_id="s1", operator="get_link", group_id=groups[0].group_id),
                PlanStep(step_id="s2", operator="compose", depends_on=("s1",)),
            ),
            groups=groups[:1],
            max_retrievals=1,
            prose_allowed=False,
            outcome="execute",
        )
    executed = template
    notes: tuple[str, ...] = ()
    if template is Template.T_ENUM:
        executed, notes = Template.T_TEXT, (ENUM_NOTE,)
    elif template is Template.T_FACT:
        # A normal-risk lookup (no amount, date or contact requested): answered as text;
        # the extractor and verifier still withhold any unverified high-risk value.
        executed = Template.T_TEXT
    return Plan(
        template=template,
        executed_template=executed,
        steps=_retrieval_steps(contract),
        groups=groups,
        max_retrievals=retrieval_bound,
        prose_allowed=True,
        unsupported=unsupported,
        outcome="execute",
        notes=notes,
    )
