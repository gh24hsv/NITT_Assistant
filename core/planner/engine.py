"""Plan selection and execution for one request (I2, I5, I8-I12).

Every question gets a typed query contract (``contracts.query``): from rules alone for
simple questions, refined by one schema-constrained model call for comparisons and
multi-part or multi-constraint questions (``core.planner.semantic``, invocation policy in
``core.planner.rules``). The deterministic compiler (``core.planner.compiler``) turns the
contract into a bounded plan; this module executes it. Evidence groups (compared items,
parts of a question) are retrieved separately from the same pinned snapshot, share the
evidence budget and are judged separately (``core.planner.sufficiency``): a comparison with
a missing side is never presented as complete.

Routes, in order (fast paths first, no LLM unless planning or prose needs it):

* **T-LINK** (navigate): ``get_link`` over the snapshot's documents. Returns verified source
  links only; no model call.
* **High-risk abstention**: the conservative detector flags fees, dates, eligibility,
  contacts or portals and no verified structured fact exists yet, so
  the answer is fixed wording plus links to the closest indexed documents, never a value.
* **T-TEXT**: ``search_text`` (FTS + identifier + dense, RRF, then cross-encoder rerank of the
  fused pool when a reranker is loaded) -> sufficiency gate -> pack ->
  verified LLM prose when a prose model is configured, otherwise verbatim excerpts.
* **Insufficient evidence**: fixed I11 wording ("in the sources I index"), with the closest
  documents labelled as possibly unrelated.

The caller pins the snapshot once and passes it in (I2). Only registered read-only operators
are called (I12); the LLM never sees SQL, URLs or page numbers it could echo into output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import psycopg

from config.answer import AnswerSettings
from config.llm import BudgetSettings
from contracts.answer import Answer, Route, Section, SourceRef
from contracts.evidence import EvidenceItem, OperatorStatus
from contracts.ids import SnapshotId
from contracts.query import (
    ConstraintSource,
    Dimension,
    EvidenceGroup,
    Goal,
    Plan,
    QueryContract,
)
from core.budget import (
    BudgetExhaustedError,
    DeadlineExceededError,
    RequestBudget,
    request_deadline,
)
from core.extract import Extraction, extract
from core.labels import source_label
from core.operators.get_link import get_link
from core.operators.search_text import (
    PassageReranker,
    QueryEncoder,
    SearchParams,
    search_text,
)
from core.pack import pack
from core.planner.compiler import compile_plan
from core.planner.prose import (
    ProseGenerator,
    ProseUnavailableError,
    evidence_block,
    load_prompt,
    outbound,
    parse_and_check,
)
from core.planner.rules import planner_reason, rule_contract
from core.planner.semantic import PlannerModel, semantic_contract
from core.planner.sufficiency import GroupCoverage, assess_group
from core.planner.understand import Understanding, understand
from core.temporal import matches, years_in
from core.verify import ClaimChecker, Support, VerifierUnavailableError, high_risk_values

NOT_FOUND = "I couldn't find official information on this in the sources I index."
SCOPE_NOTE = (
    "The index currently holds a development subset of NITT web pages and documents, so"
    " this says nothing about what the NITT website itself contains."
)
APPLICABILITY_NOTE = (
    "Applicability not verified: effective dates are not extracted from these sources yet,"
    " so check the date and status of the cited document before relying on it."
)
_RISK_LABELS = {
    "fee": "fees and payments",
    "deadline_or_date": "dates and deadlines",
    "eligibility": "eligibility",
    "office_holder_or_contact": "office holders and contact details",
    "portal_or_link": "portals and links",
    "ambiguous": "specific figures",
}
CLARIFY = (
    "I can't tell what this refers to on its own. Please ask the full question, naming the"
    " programme, document, form or office you mean."
)
_YEAR_DIMENSIONS = (
    Dimension.ACADEMIC_YEAR,
    Dimension.ADMISSION_BATCH,
    Dimension.PUBLICATION_YEAR,
    Dimension.DOCUMENT_EDITION,
)


@dataclass(frozen=True)
class EngineDeps:
    encoder: QueryEncoder
    prose: ProseGenerator | None = None
    settings: AnswerSettings = field(default_factory=AnswerSettings)
    budget: BudgetSettings = field(default_factory=BudgetSettings)
    checker: ClaimChecker | None = None
    reranker: PassageReranker | None = None
    planner: PlannerModel | None = None


class _Sources:
    """Assigns one citation marker per document, in order of first use."""

    def __init__(self) -> None:
        self._by_doc: dict[int, int] = {}
        self._refs: dict[int, dict[str, Any]] = {}

    def cite(self, item: EvidenceItem) -> int:
        c = item.citation
        doc = int(c.doc_version_id)
        if doc not in self._by_doc:
            marker = len(self._by_doc) + 1
            self._by_doc[doc] = marker
            self._refs[marker] = {
                "marker": marker,
                "title": c.title,
                "label": source_label(c.title, c.canonical_url),
                "url": c.canonical_url,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "doc_version_id": c.doc_version_id,
                "raw_sha256": c.raw_sha256,
                "first_observed_at": c.first_observed_at,
                "evidence_ids": [item.evidence_id],
                "years": list(years_in(f"{c.title or ''} {c.canonical_url} {item.header}")),
            }
            return marker
        marker = self._by_doc[doc]
        ref = self._refs[marker]
        if item.evidence_id not in ref["evidence_ids"]:
            ref["evidence_ids"].append(item.evidence_id)
        if c.page_start is not None:
            ref["page_start"] = min(p for p in (ref["page_start"], c.page_start) if p is not None)
            ref["page_end"] = max(p for p in (ref["page_end"], c.page_end) if p is not None)
        for y in years_in(item.header):
            if y not in ref["years"]:
                ref["years"].append(y)
        return marker

    def refs(self) -> tuple[SourceRef, ...]:
        return tuple(
            SourceRef(
                marker=r["marker"],
                title=r["title"],
                label=r["label"],
                url=r["url"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                doc_version_id=r["doc_version_id"],
                raw_sha256=r["raw_sha256"],
                first_observed_at=r["first_observed_at"],
                evidence_ids=tuple(r["evidence_ids"]),
                years_mentioned=tuple(r["years"]),
            )
            for r in self._refs.values()
        )


def _heading(header: str) -> str | None:
    """The last two levels of the passage's heading path, or None when they contain a
    high-risk value (the excerpt guard applies to headings as well as text)."""
    parts = [p.strip() for p in header.split(">") if p.strip()]
    heading = " > ".join(parts[-2:]) if parts else header
    return None if high_risk_values(heading) else heading


def _top_dense(items: list[EvidenceItem]) -> float | None:
    values = [s.score for it in items for s in it.scores if s.channel == "dense"]
    return max(values) if values else None


def _temporal_order(items: list[EvidenceItem], years: tuple[str, ...]) -> list[EvidenceItem]:
    """Soft preference: evidence naming an explicitly requested year first; nothing is
    dropped, because unknown metadata never excludes."""
    if not years:
        return items
    return sorted(items, key=lambda it: not _names_year(it, years))


def _names_year(item: EvidenceItem, years: tuple[str, ...]) -> bool:
    c = item.citation
    named = years_in(f"{c.title or ''} {c.canonical_url} {item.header}")
    return any(matches(y, named) for y in years)


def _distinct_documents(items: list[EvidenceItem], limit: int) -> list[EvidenceItem]:
    seen: set[int] = set()
    out = []
    for it in items:
        doc = int(it.citation.doc_version_id)
        if doc not in seen:
            seen.add(doc)
            out.append(it)
        if len(out) == limit:
            break
    return out


def _link_sections(items: list[EvidenceItem], sources: _Sources) -> list[Section]:
    return [
        Section(
            kind="link", text=source_label(it.citation.title, it.citation.canonical_url), cites=(m,)
        )
        for it in items
        for m in (sources.cite(it),)
    ]


@dataclass
class _Request:
    snapshot_id: SnapshotId
    u: Understanding
    budget: RequestBudget
    sources: _Sources
    trace: dict[str, Any]
    started: float
    categories: tuple[str, ...]

    def answer(self, route: Route, sections: list[Section]) -> Answer:
        self.trace["route"] = route.value
        self.trace["llm_calls"] = len(self.budget.calls)
        self.trace["llm_tokens"] = self.budget.tokens_used
        self.trace["total_ms"] = round((time.perf_counter() - self.started) * 1000, 1)
        return Answer(
            route=route,
            snapshot_id=self.snapshot_id,
            question_redacted=self.u.question,
            sections=tuple(sections),
            sources=self.sources.refs(),
            risk_categories=self.categories,
            explicit_years=self.u.explicit_years,
            trace=self.trace,
        )


@dataclass
class _Group:
    """One evidence group's retrieval and judgement."""

    group: EvidenceGroup
    years: tuple[str, ...]
    items: list[EvidenceItem] = field(default_factory=list)
    packed: list[EvidenceItem] = field(default_factory=list)
    extraction: Extraction | None = None
    coverage: GroupCoverage | None = None
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def top_dense(self) -> float | None:
        return _top_dense(self.items)

    @property
    def missing(self) -> bool:
        return self.coverage is not None and self.coverage.status == "missing"


def answer_question(
    conn: psycopg.Connection[Any], snapshot_id: SnapshotId, question: str, deps: EngineDeps
) -> Answer:
    """Answer one question. One deadline covers the whole request: planning, retrieval,
    shared-model waits, model calls and verification all draw on it (``core.budget``). Each
    SQL statement is bounded by what is left of it when the request starts."""
    started = time.perf_counter()
    budget = RequestBudget(deps.budget, deps.settings.request_deadline_s)
    u = understand(question)
    trace: dict[str, Any] = {"deadline_s": deps.settings.request_deadline_s}
    req = _Request(snapshot_id, u, budget, _Sources(), trace, started, u.risk.categories)
    try:
        with request_deadline(budget):
            conn.execute(
                "SELECT set_config('statement_timeout', %s, false)",
                (f"{max(1, int(budget.remaining_s * 1000))}ms",),
            )
            return _answer_question(conn, req, deps)
    except (DeadlineExceededError, psycopg.errors.QueryCanceled) as exc:
        trace["error"] = f"{type(exc).__name__}: {exc}"
        req.sources = _Sources()
        sections = [Section(kind="notice", text="The request took too long. Please retry.")]
        return req.answer(Route.ERROR, sections)


def _plan(u: Understanding, deps: EngineDeps, req: _Request) -> tuple[QueryContract, Plan]:
    """The query contract (rules, refined by the semantic planner when the invocation policy
    asks for it and time and budget allow) and its compiled plan."""
    cfg = deps.settings
    rule = rule_contract(u)
    reason = planner_reason(u, rule)
    info: dict[str, Any] = {"invoked": False, "reason": reason}
    contract = rule
    if reason is None:
        info["skipped"] = "fast path: rules suffice"
    elif not cfg.planner_enabled:
        info["skipped"] = "disabled in config"
    elif deps.planner is None:
        info["skipped"] = "not configured"
    elif req.budget.calls_left < 2:
        info["skipped"] = "LLM call budget: the answer needs the remaining calls"
    elif req.budget.remaining_s < cfg.min_seconds_for_planner:
        info["skipped"] = "request deadline too close"
    else:
        timeout = min(cfg.planner_timeout_s, req.budget.remaining_s - cfg.min_seconds_for_prose)
        result = semantic_contract(rule, deps.planner, req.budget, timeout)
        info |= {
            "invoked": True,
            "model": deps.planner.model_id,
            "status": result.status,
            "ms": result.ms,
            "tokens": result.tokens,
            **({"detail": result.detail} if result.detail else {}),
            **result.notes,
        }
        contract = result.contract
    if rule.risk == "high" and contract.risk != "high":  # defence in depth: never downgrade
        contract = rule
    plan = compile_plan(contract)
    req.trace["planner"] = info
    req.trace["contract"] = contract_summary(contract)
    req.trace["plan"] = plan_summary(plan)
    return contract, plan


def contract_summary(contract: QueryContract) -> dict[str, Any]:
    """Sanitised view of a contract for traces: redacted-question spans and enum values."""

    def constraints(cs: tuple[Any, ...]) -> list[str]:
        return [f"{c.dimension.value}={c.value} ({c.source.value})" for c in cs]

    return {
        "origin": contract.origin,
        "goal": contract.goal.value,
        "output_type": contract.output_type.value,
        "capabilities": [c.value for c in contract.required_capabilities],
        "constraints": constraints(contract.constraints),
        "groups": [
            {
                "id": g.group_id,
                "label": g.label,
                "query": g.query,
                "constraints": constraints(g.constraints),
            }
            for g in contract.groups
        ],
        "ambiguities": [a.kind for a in contract.ambiguities],
        "requires_complete_results": contract.requires_complete_results,
        "risk": contract.risk,
        "risk_categories": list(contract.risk_categories),
    }


def plan_summary(plan: Plan) -> dict[str, Any]:
    return {
        "template": plan.template.value,
        "executed_template": plan.executed_template.value,
        "outcome": plan.outcome,
        "operators": [s.operator + (f"[{s.group_id}]" if s.group_id else "") for s in plan.steps],
        "max_retrievals": plan.max_retrievals,
        "prose_allowed": plan.prose_allowed,
        "unsupported": [c.value for c in plan.unsupported],
    }


def plan_view(trace: dict[str, Any]) -> dict[str, Any]:
    """Compact developer view of how a request was planned and executed: enum values,
    counts and timings only, no question text, quotes or model output."""
    planner = trace.get("planner", {})
    plan = trace.get("plan", {})
    contract = trace.get("contract", {})
    return {
        "planner": (
            f"{planner.get('status')} in {planner.get('ms')} ms"
            if planner.get("invoked")
            else f"not called ({planner.get('skipped', 'n/a')})"
        ),
        "contract": f"{contract.get('origin')}: {contract.get('goal')}",
        "constraints": len(contract.get("constraints", []))
        + sum(len(g.get("constraints", [])) for g in contract.get("groups", [])),
        "template": plan.get("template"),
        "executed": plan.get("executed_template"),
        "outcome": plan.get("outcome"),
        "operators": plan.get("operators", []),
        "unsupported": plan.get("unsupported", []),
        "groups": [f"{g['group']}: {g['status']}" for g in trace.get("groups", [])],
        "retrieval_ms": [g.get("total_ms") for g in trace.get("group_search", [])],
        "rerank_ms": [g.get("rerank_ms") for g in trace.get("group_search", [])],
        "llm_calls": trace.get("llm_calls"),
        "total_ms": trace.get("total_ms"),
    }


def _group_years(
    contract: QueryContract, group: EvidenceGroup, u: Understanding, single: bool
) -> tuple[str, ...]:
    """Years that should steer candidate selection for this group. A single-group question
    uses every year it names; a group of a comparison uses only its own and shared ones."""
    if single:
        return u.explicit_years
    years = [
        c.value
        for c in (*contract.constraints, *group.constraints)
        if c.dimension in _YEAR_DIMENSIONS and c.source is ConstraintSource.EXPLICIT
    ]
    # bare years the group's own label names ("MBA fee for 2024")
    named = years_in(group.label)
    years += [y for y in u.explicit_years if matches(y, named)]
    return tuple(dict.fromkeys(years))


def _retrieve(
    conn: psycopg.Connection[Any],
    req: _Request,
    deps: EngineDeps,
    query: str,
    years: tuple[str, ...],
    rerank: bool,
) -> tuple[OperatorStatus, str | None, list[EvidenceItem], dict[str, Any]]:
    """``search_text`` for one group on the pinned snapshot. With explicit years the
    candidate pool is doubled and evidence naming them comes first, so a requested edition
    or year reaches the context; nothing is excluded for unknown or other years."""
    cfg = deps.settings
    use_rerank = rerank and deps.reranker is not None and cfg.rerank.enabled
    diag: dict[str, Any] = {}
    if use_rerank and req.budget.remaining_s < cfg.rerank.min_seconds_left:
        use_rerank = False  # a forward pass cannot be interrupted once started
        diag["rerank"] = "skipped: request deadline too close"
        req.trace["rerank"] = diag["rerank"]
    k = cfg.retrieval_k * 2 if years else cfg.retrieval_k
    result = search_text(
        conn,
        req.snapshot_id,
        query,
        encoder=deps.encoder,
        params=SearchParams(
            k=k,
            rerank_pool=max(cfg.rerank.pool, k),
            rerank_passage_chars=cfg.rerank.passage_chars,
        ),
        reranker=deps.reranker if use_rerank else None,
    )
    diag |= {"status": result.status.value, **result.diagnostics}
    items = _temporal_order(list(result.items), years)[: cfg.retrieval_k]
    return result.status, result.error, items, diag


def _answer_question(conn: psycopg.Connection[Any], req: _Request, deps: EngineDeps) -> Answer:
    cfg, u, trace = deps.settings, req.u, req.trace
    trace |= {
        "snapshot_id": req.snapshot_id,
        "risk": u.risk.risk.value,
        "risk_reasons": list(u.risk.reasons),
        "risk_detector": u.risk.detector_version,
        "redactions": u.redactions,
        "identifiers": list(u.identifiers),
        "navigational": u.navigational,
        "llm_calls": 0,
    }
    if not u.search_query:
        return req.answer(
            Route.INSUFFICIENT, [Section(kind="notice", text="Please type a question.")]
        )

    contract, plan = _plan(u, deps, req)
    req.categories = tuple(dict.fromkeys((*u.risk.categories, *contract.risk_categories)))
    if plan.outcome == "clarify":
        return req.answer(Route.INSUFFICIENT, [Section(kind="notice", text=CLARIFY)])

    # T-LINK fast path (no LLM)
    if u.navigational and u.link_purpose:
        links = get_link(conn, req.snapshot_id, u.link_purpose)
        trace["get_link"] = {"status": links.status.value, **links.diagnostics}
        if links.status is OperatorStatus.OK:
            items = _temporal_order(list(links.items), u.explicit_years)
            sections = [
                Section(
                    kind="notice",
                    text="These official NITT pages and documents in the index match your request:",
                ),
                *_link_sections(items, req.sources),
            ]
            return req.answer(Route.NAVIGATE, sections)

    # Abstention (high risk, or a capability that does not exist) only links documents:
    # rerank latency buys nothing there.
    abstain = contract.risk == "high" or plan.outcome == "abstain"
    single = len(plan.groups) == 1
    groups: list[_Group] = []
    for group in plan.groups:
        g = _Group(group, _group_years(contract, group, u, single))
        status, error, g.items, g.trace = _retrieve(
            conn, req, deps, group.query, g.years, rerank=not abstain
        )
        if status is OperatorStatus.ERROR:
            trace["error"] = error
            trace["search_text"] = g.trace
            notice = "Something went wrong while searching. Please retry."
            return req.answer(Route.ERROR, [Section(kind="notice", text=notice)])
        groups.append(g)
    trace["search_text"] = groups[0].trace
    trace["top_dense_cosine"] = groups[0].top_dense
    if not single:
        trace["group_search"] = [{"group": g.group.group_id, **_timings(g.trace)} for g in groups]

    if abstain:
        return _abstain(req, plan, groups, cfg)
    return _execute(conn, req, deps, contract, plan, groups)


def _timings(diag: dict[str, Any]) -> dict[str, Any]:
    keys = ("status", "total_ms", "encode_ms", "dense_ms", "fts_ms", "rerank_ms", "rerank_pool")
    return {k: diag[k] for k in keys if k in diag}


def _abstain(req: _Request, plan: Plan, groups: list[_Group], cfg: AnswerSettings) -> Answer:
    topics = ", ".join(dict.fromkeys(_RISK_LABELS.get(c, c) for c in req.categories))
    topics = topics or _RISK_LABELS["ambiguous"]
    sections = [
        Section(
            kind="notice",
            text=(
                f"This question involves {topics}. I only state such details when they are"
                " verified against structured official records, and verified records for"
                " this are not available yet, so I won't quote a value from unverified text."
            ),
        )
    ]
    if len(groups) > 1:
        sections.append(
            Section(
                kind="notice",
                text="I can't compare these values, but here are the documents for each part:",
            )
        )
    per_group = cfg.max_link_sources if len(groups) == 1 else max(1, cfg.max_link_sources - 1)
    for g in groups:
        related = _distinct_documents(g.items, per_group)
        if not related:
            if len(groups) > 1:
                sections.append(
                    Section(
                        kind="notice",
                        text=f"For “{g.group.label}”: no matching document in the index.",
                        group=g.group.group_id,
                    )
                )
            continue
        label = "Official documents in the index that look relevant; please check them directly"
        if len(groups) > 1:
            label = f"For “{g.group.label}”, documents that look relevant"
        if g.years:
            asked = ", ".join(g.years)
            if _names_year(related[0], g.years):
                label += f" (documents naming {asked} are listed first)"
            else:
                label += f" (none of them names {asked})"
        group_id = g.group.group_id if len(groups) > 1 else None
        sections.append(Section(kind="notice", text=label + ":", group=group_id))
        sections.extend(
            s.model_copy(update={"group": group_id}) for s in _link_sections(related, req.sources)
        )
    sections.extend(Section(kind="notice", text=n) for n in plan.notes)
    return req.answer(Route.ABSTAIN_HIGH_RISK, sections)


def _judge(
    g: _Group,
    contract: QueryContract,
    deps: EngineDeps,
    token_budget: int,
    u: Understanding,
    in_context: bool,
) -> None:
    cfg = deps.settings
    g.packed = pack(g.items, token_budget, cfg.max_chunks_per_document)
    g.extraction = extract(
        g.group.query,
        g.packed,
        min_overlap=cfg.min_sentence_overlap,
        max_excerpts=cfg.max_excerpts,
        max_chars=cfg.max_excerpt_chars,
        procedural=u.procedural,
        in_context=in_context,
    )
    shared = tuple(c for c in contract.constraints if c.source is ConstraintSource.EXPLICIT)
    attempts = g.coverage.attempts + 1 if g.coverage else 1
    g.coverage = assess_group(
        g.group,
        shared,
        contract.identifiers,
        g.items,
        g.extraction,
        g.top_dense,
        cfg.min_top_dense_cosine,
    )
    g.coverage.attempts = attempts


def _excerpt_sections(
    g: _Group, sources: _Sources, limit: int, group_id: str | None
) -> list[Section]:
    """Consecutive spans of one passage become one section under its heading."""
    assert g.extraction is not None
    by_id = {it.evidence_id: it for it in g.packed}
    out: list[Section] = []
    last: str | None = None
    for ex in g.extraction.excerpts[:limit]:
        item = by_id[ex.evidence_id]
        if out and ex.evidence_id == last:
            prev = out[-1]
            out[-1] = prev.model_copy(update={"text": f"{prev.text}\n{ex.text}"})
        else:
            out.append(
                Section(
                    kind="excerpt",
                    text=ex.text,
                    cites=(sources.cite(item),),
                    heading=_heading(item.header),
                    group=group_id,
                )
            )
        last = ex.evidence_id
    return out


def _unconfirmed_notice(g: _Group, group_id: str | None) -> list[Section]:
    if g.coverage is None or not g.coverage.unconfirmed:
        return []
    quoted = ", ".join(f"“{c.quote}”" for c in g.coverage.unconfirmed)
    return [
        Section(
            kind="notice",
            text=(
                f"The passages found do not mention {quoted}, so they may be for a different"
                " programme, year or document; check the cited sources."
            ),
            group=group_id,
        )
    ]


def _execute(
    conn: psycopg.Connection[Any],
    req: _Request,
    deps: EngineDeps,
    contract: QueryContract,
    plan: Plan,
    groups: list[_Group],
) -> Answer:
    cfg, u, trace = deps.settings, req.u, req.trace
    single = len(groups) == 1
    # Groups share the evidence budget: none can crowd out another.
    share = max(cfg.min_group_tokens, cfg.evidence_token_budget // len(groups))
    retrievals = len(groups)
    for g in groups:
        _judge(g, contract, deps, share, u, not single)
        # One bounded corrective retrieval for a missing group of a multi-part question:
        # its label alone, without the shared aspect words.
        alt = g.group.label
        if (
            g.missing
            and not single
            and retrievals < plan.max_retrievals
            and " ".join(alt.lower().split()) != " ".join(g.group.query.lower().split())
            and req.budget.remaining_s >= cfg.rerank.min_seconds_left
        ):
            retrievals += 1
            status, _, items, diag = _retrieve(conn, req, deps, alt, g.years, rerank=True)
            g.trace["corrective"] = _timings(diag)
            if status is OperatorStatus.OK:
                previous = (g.items, g.packed, g.extraction, g.coverage)
                g.items = items
                _judge(g, contract, deps, share, u, not single)
                if g.missing:  # keep the first attempt's evidence for the links
                    attempts = g.coverage.attempts if g.coverage else 2
                    g.items, g.packed, g.extraction, g.coverage = previous
                    if g.coverage:
                        g.coverage.attempts = attempts
    trace["retrievals"] = retrievals
    trace["groups"] = [g.coverage.summary() for g in groups if g.coverage]
    trace["packed"] = [it.evidence_id for g in groups for it in g.packed]
    withheld = sum(g.extraction.withheld for g in groups if g.extraction)
    first = groups[0].extraction
    assert first is not None
    trace["extraction"] = {
        "excerpts": sum(len(g.extraction.excerpts) for g in groups if g.extraction),
        "withheld_high_risk": withheld,
        "best_overlap": first.best_overlap,
    }

    if all(g.missing for g in groups):
        related = _distinct_documents([it for g in groups for it in g.items], cfg.max_link_sources)
        sections = [Section(kind="notice", text=NOT_FOUND), Section(kind="notice", text=SCOPE_NOTE)]
        if related:
            sections.append(
                Section(kind="notice", text="Closest indexed documents (they may not answer this):")
            )
            sections.extend(_link_sections(related, req.sources))
        return req.answer(Route.INSUFFICIENT, sections)

    notes = [Section(kind="notice", text=n) for n in plan.notes]
    notes.append(Section(kind="notice", text=APPLICABILITY_NOTE))
    if withheld:
        notes.append(
            Section(
                kind="notice",
                text=(
                    f"{withheld} matching line(s) containing amounts, dates or contact"
                    " details were withheld because they are not verified; see the cited sources."
                ),
            )
        )

    if single:
        g = groups[0]
        prose = _verified_prose(u, g.packed, deps, req.sources, trace, req.budget)
        assert g.extraction is not None
        limit = 2 if prose else len(g.extraction.excerpts)
        sections = [
            *prose,
            *_excerpt_sections(g, req.sources, limit, None),
            *_unconfirmed_notice(g, None),
            *notes,
        ]
        route = Route.TEXT_GENERATED if prose else Route.TEXT_EXTRACTIVE
        return req.answer(route, sections)

    # Several groups: prose only when every group is established, so a model never writes a
    # comparison or a combined answer over a missing or unconfirmed side.
    complete = all(g.coverage and g.coverage.status == "established" for g in groups)
    prose = []
    if plan.prose_allowed and complete:
        packed: list[EvidenceItem] = []
        labels: list[str] = []
        seen: set[str] = set()
        for g in groups:
            for it in g.packed:
                if it.evidence_id not in seen:
                    seen.add(it.evidence_id)
                    packed.append(it)
                    labels.append(g.group.label)
        prose = _verified_prose(u, packed, deps, req.sources, trace, req.budget, labels)
    elif deps.prose is not None:
        trace["prose"] = "skipped: not every evidence group is established"
    missing = [g.group.label for g in groups if g.missing]
    sections = [*prose]
    if missing:
        names = ", ".join(f"“{m}”" for m in missing)
        lead = (
            "This is not a complete comparison"
            if contract.goal is Goal.COMPARE
            else "Only part of the question is answered"
        )
        sections.append(
            Section(kind="notice", text=f"{lead}: nothing in the indexed sources covers {names}.")
        )
    per_group = 1 if prose else max(2, cfg.max_excerpts // len(groups))
    for g in groups:
        gid = g.group.group_id
        label = g.group.label[:1].upper() + g.group.label[1:]
        sections.append(Section(kind="notice", text=f"{label}:", group=gid))
        if g.missing:
            sections.append(
                Section(kind="notice", text="No matching passage in the index.", group=gid)
            )
            continue
        sections.extend(_excerpt_sections(g, req.sources, per_group, gid))
        sections.extend(_unconfirmed_notice(g, gid))
    sections.extend(notes)
    route = Route.TEXT_GENERATED if prose else Route.TEXT_EXTRACTIVE
    return req.answer(route, sections)


def _verified_prose(
    u: Understanding,
    packed: list[EvidenceItem],
    deps: EngineDeps,
    sources: _Sources,
    trace: dict[str, Any],
    budget: RequestBudget,
    groups: list[str] | None = None,
) -> list[Section]:
    """Verified LLM prose, or [] (the caller then shows excerpts). Never raises for model
    problems: they are recorded in the trace and the answer degrades to extractive."""
    if deps.prose is None:
        trace["prose"] = "not_configured"
        return []
    prompt = load_prompt(deps.settings.prompt_version)
    checker = deps.checker
    if checker is None:  # fail closed: prose is never shown without a claim checker
        trace["prose"] = "no_claim_checker"
        return []
    if budget.remaining_s < deps.settings.min_seconds_for_prose:
        trace["prose"] = "skipped: request deadline too close"
        return []
    evidence = evidence_block(packed, groups)
    trace["outbound_redactions"] = {k: v for k, v in evidence.counts.items() if v}
    user = prompt.user_template.format(question=u.question, evidence=evidence.text)
    trace["prompt_version"] = prompt.version
    trace["prose_model"] = deps.prose.model_id
    trace["claim_checker"] = checker.version
    attempts: list[dict[str, Any]] = []
    try:
        for attempt in (1, 2):
            sent = outbound(user)
            redacted = trace["outbound_redactions"]
            for key, count in sent.counts.items():
                if count:
                    redacted[key] = redacted.get(key, 0) + count
            text = deps.prose.generate(outbound(prompt.system).text, sent.text, budget)
            t = time.perf_counter()
            check = parse_and_check(text, packed, checker)
            attempts.append(
                {
                    "problems": check.problems,
                    "kept": len(check.sentences),
                    "checked": len(check.verdicts),
                    "verdicts": [v.support.value for v in check.verdicts],
                    "scores": [v.score for v in check.verdicts],
                    "details": [v.detail for v in check.verdicts],
                    "verify_ms": round((time.perf_counter() - t) * 1000, 1),
                }
            )
            if budget.remaining_s <= 0:
                trace["prose"] = "rejected: request deadline passed during verification"
                return []
            if any(v.support is Support.CONTRADICTED for v in check.verdicts):
                trace["prose"] = "rejected: a claim contradicts its cited evidence"
                return []
            if check.insufficient:
                trace["prose"] = "model_declined"
                return []
            if check.problems and attempt == 1 and budget.calls_left > 0:
                user += (
                    "\n\nYour previous answer broke the rules: "
                    + "; ".join(check.problems[:5])
                    + ". Rewrite it following every rule."
                )
                continue
            if (
                check.problems
                or not check.sentences
                or len(check.sentences) * 2 < len(check.verdicts)
            ):
                trace["prose"] = "rejected"
                return []
            trace["prose"] = "verified"
            return [
                Section(
                    kind="prose",
                    text=s.text,
                    cites=tuple(dict.fromkeys(sources.cite(packed[i]) for i in s.evidence)),
                )
                for s in check.sentences
            ]
    except (ProseUnavailableError, BudgetExhaustedError, VerifierUnavailableError) as exc:
        trace["prose"] = f"unavailable: {type(exc).__name__}: {exc}"
        return []
    finally:
        trace["llm_calls"] = len(budget.calls)
        trace["llm_tokens"] = budget.tokens_used
        trace["prose_attempts"] = attempts
    return []
