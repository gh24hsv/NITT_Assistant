"""Shared contracts: evidence types, request budget, redaction (I14), high-risk
detection and the verifier's placeholder lint and rendering (I8, I9, I11)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from config.llm import BudgetSettings, LLMRole, LLMSettings
from contracts.evidence import (
    AnswerState,
    Citation,
    EvidenceAnchor,
    EvidenceItem,
    OperatorResult,
    OperatorStatus,
    PdfQuoteLocator,
    TableCellLocator,
)
from contracts.ids import ChunkId, DocVersionId, ParseRevisionId, SnapshotId
from core.budget import BudgetExhaustedError, RequestBudget
from core.redact import redact
from core.risk import Risk, assess
from core.verify import (
    ProvenanceError,
    RenderError,
    VerifiedValue,
    check_provenance,
    lint_prose,
    render,
)

SHA = "a" * 64
NOW = datetime(2026, 12, 5, tzinfo=UTC)


def item(
    chunk: int = 1,
    snapshot: int = 7,
    state: AnswerState = AnswerState.APPLICABLE,
    conditions: tuple[str, ...] = (),
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"chunk:{chunk}",
        snapshot_id=SnapshotId(snapshot),
        chunk_id=ChunkId(chunk),
        parse_revision_id=ParseRevisionId(3),
        block_ids=(11, 12),
        header="Hostel > Rules",
        text="Visitors are allowed until 7 pm.",
        citation=Citation(
            canonical_url="https://www.nitt.edu/x",
            raw_sha256=SHA,
            doc_version_id=DocVersionId(5),
            first_observed_at=NOW,
            page_start=2,
            page_end=2,
        ),
        answer_state=state,
        unresolved_conditions=conditions,
    )


# --- evidence contracts --------------------------------------------------------------


def test_anchor_is_source_independent_and_validated() -> None:
    anchor = EvidenceAnchor.model_validate(
        {
            "canonical_url": "https://www.nitt.edu/fees.pdf",
            "raw_sha256": SHA,
            "locator": {
                "kind": "table_cell",
                "table_caption": "Hostel fee",
                "row_labels": ["M.Tech.", "New"],
                "column_labels": ["Mess advance"],
            },
        }
    )
    assert isinstance(anchor.locator, TableCellLocator)
    assert "id" not in EvidenceAnchor.model_fields  # never database ids
    with pytest.raises(ValidationError):
        EvidenceAnchor(
            canonical_url="https://x",
            raw_sha256="bad",
            locator=PdfQuoteLocator(page=1, quote="long enough quote"),
        )
    with pytest.raises(ValidationError):
        PdfQuoteLocator(page=0, quote="long enough quote")


def test_answer_state_worst_and_eligibility() -> None:
    assert AnswerState.worst([AnswerState.APPLICABLE, AnswerState.UNKNOWN]) is AnswerState.UNKNOWN
    assert AnswerState.worst([AnswerState.UNKNOWN, AnswerState.INAPPLICABLE]) is (
        AnswerState.INAPPLICABLE
    )
    assert not AnswerState.INAPPLICABLE.retrieval_eligible
    with pytest.raises(ValidationError, match="unresolved conditions"):
        item(state=AnswerState.UNKNOWN)
    assert item(state=AnswerState.UNKNOWN, conditions=("academic_year",)).retrieval_eligible


def test_operator_result_enforces_snapshot_eligibility_and_status() -> None:
    ok = OperatorResult(
        operator="search_text", snapshot_id=SnapshotId(7), status=OperatorStatus.OK, items=(item(),)
    )
    assert ok.items[0].evidence_id == "chunk:1"
    with pytest.raises(ValidationError, match="I2"):
        OperatorResult(
            operator="search_text",
            snapshot_id=SnapshotId(8),
            status=OperatorStatus.OK,
            items=(item(),),
        )
    with pytest.raises(ValidationError, match="I5"):
        OperatorResult(
            operator="search_text",
            snapshot_id=SnapshotId(7),
            status=OperatorStatus.OK,
            items=(item(state=AnswerState.INAPPLICABLE),),
        )
    with pytest.raises(ValidationError, match="status ok"):
        OperatorResult(
            operator="search_text",
            snapshot_id=SnapshotId(7),
            status=OperatorStatus.NOT_FOUND,
            items=(item(),),
        )
    with pytest.raises(ValidationError, match="error is set"):
        OperatorResult(
            operator="search_text", snapshot_id=SnapshotId(7), status=OperatorStatus.ERROR
        )


def test_citation_needs_aware_time_and_ordered_pages() -> None:
    with pytest.raises(ValidationError):
        Citation(
            canonical_url="https://x",
            raw_sha256=SHA,
            doc_version_id=DocVersionId(1),
            first_observed_at=datetime(2026, 1, 1),
        )
    with pytest.raises(ValidationError):
        Citation(
            canonical_url="https://x",
            raw_sha256=SHA,
            doc_version_id=DocVersionId(1),
            first_observed_at=NOW,
            page_start=3,
            page_end=2,
        )


# --- LLM configuration and request budget ------------------------------


def test_llm_models_follow_d017_and_are_unverified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("NITT_GROQ_API_KEY", raising=False)
    settings = LLMSettings(_env_file=None)
    assert settings.model_for(LLMRole.QUERY_CONTRACT).model_id == "openai/gpt-oss-20b"
    assert settings.model_for(LLMRole.METADATA).model_id == "openai/gpt-oss-20b"
    assert settings.model_for(LLMRole.ANSWER).model_id == "openai/gpt-oss-120b"
    assert settings.model_for(LLMRole.LEGACY_BASELINE).model_id == "openai/gpt-oss-120b"
    assert settings.budget.max_llm_calls == 3
    assert not settings.verified_on_account
    assert settings.api_key is None
    assert "tools" not in str(LLMSettings.model_fields)  # no setting can enable provider tools


def test_request_budget_counts_retries_tokens_and_deadline() -> None:
    now = [0.0]
    budget = RequestBudget(
        BudgetSettings(max_total_tokens=1000), deadline_s=6.0, clock=lambda: now[0]
    )
    first = budget.acquire(LLMRole.QUERY_CONTRACT)
    budget.charge(first, 300, 100)
    retry = budget.acquire(LLMRole.QUERY_CONTRACT)
    assert retry.attempt == 2
    assert budget.max_output_tokens(5000) == 600
    budget.acquire(LLMRole.ANSWER)
    with pytest.raises(BudgetExhaustedError, match="3 LLM calls"):
        budget.acquire(LLMRole.ANSWER)
    late = RequestBudget(BudgetSettings(), deadline_s=6.0, clock=lambda: now[0])
    now[0] = 7.0
    with pytest.raises(BudgetExhaustedError, match="deadline"):
        late.acquire(LLMRole.ANSWER)
    with pytest.raises(ValidationError):
        BudgetSettings(max_llm_calls=4)


# --- redaction (I14) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my roll no is 106121045, fee?", "my roll no is [ROLL_NO], fee?"),
        ("call 9876543210 or +91 98765 43210", "call [PHONE] or [PHONE]"),
        ("office 0431-2503000", "office [PHONE]"),
        ("mail me at a.b+c@nitt.edu please", "mail me at [EMAIL] please"),
        ("hostel fee is 1,25,000 for 2026-27", "hostel fee is 1,25,000 for 2026-27"),
        ("course CSPC31 in semester 5", "course CSPC31 in semester 5"),
    ],
)
def test_redaction(text: str, expected: str) -> None:
    assert redact(text).text == expected


# --- high-risk detection -------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is the hostel fee for new M.Tech students?",
        "last date to pay the semester fees",
        "When does the even semester start?",
        "Am I eligible for the merit scholarship with 8.2 CGPA?",
        "Who is the Dean of Students?",
        "phone number of the hospital",
        "link to the MIS portal",
        "How much is the mess bill",
        "JoSAA closing rank for CSE",
        "",
        "2026",
    ],
)
def test_high_risk_queries(query: str) -> None:
    assert assess(query).risk is Risk.HIGH


@pytest.mark.parametrize(
    "query",
    [
        "How do I apply for a bonafide certificate?",
        "What facilities does the central library have?",
        "Explain the procedure to obtain a transcript",
        "What are the rules for hostel visitors?",
    ],
)
def test_normal_risk_queries(query: str) -> None:
    assessment = assess(query)
    assert assessment.risk is Risk.NORMAL, assessment.reasons


# --- verifier: lint, render, provenance (I8, I9, I11) -------------------------------


def test_lint_accepts_values_only_inside_placeholders() -> None:
    assert lint_prose("Visitors may stay until {{visit_end.value}} {{visit_end.cite}}.").ok
    for bad in (
        "Visitors may stay until 7 pm.",
        "The fee is ₹ {{fee.value}}.",
        "Write to dean@nitt.edu.",
        "See www.nitt.edu for details.",
        "It costs fifty thousand.",
        "The website does not mention the hostel fee.",
        "Pay before {{deadline.value}",
    ):
        assert not lint_prose(bad).ok, bad


def test_render_fills_only_verified_values() -> None:
    values = {"fee": VerifiedValue("₹ 45,000", "[1]", ("chunk:1",))}
    assert render("The fee is {{fee.value}} {{fee.cite}}.", values) == "The fee is ₹ 45,000 [1]."
    with pytest.raises(RenderError):
        render("Due {{deadline.value}}", values)


def test_provenance_rejects_evidence_outside_the_pinned_results() -> None:
    check_provenance(["chunk:1"], [item(1)])
    with pytest.raises(ProvenanceError):
        check_provenance(["chunk:1", "chunk:99"], [item(1)])


def test_redaction_counts_and_keeps_grouped_amounts() -> None:
    result = redact("106121045. 106121046, and 1,061,210,450")
    assert result.text == "[ROLL_NO]. [ROLL_NO], and 1,061,210,450"
    assert result.counts == {"email": 0, "phone": 0, "roll_number": 2}


def test_calls_that_cannot_fit_the_token_budget_are_never_sent() -> None:
    limits = BudgetSettings(max_total_tokens=1000, max_input_tokens_per_call=900)
    budget = RequestBudget(limits, deadline_s=6.0)
    # one estimated token per three bytes
    with pytest.raises(BudgetExhaustedError, match="per-call limit"):
        budget.output_cap("x" * 2730, 500)  # 910 tokens
    assert budget.output_cap("x" * 1500, 900) == 500  # 1000 - 500
    with pytest.raises(BudgetExhaustedError, match="too small"):
        budget.output_cap("x" * 2400, 900)  # leaves 200 < min_output_tokens (256)
    assert budget.calls == []  # nothing was acquired, so nothing was sent


def test_waiting_for_a_shared_model_is_bounded_by_the_request_deadline() -> None:
    import threading
    import time

    from core.budget import DeadlineExceededError, acquire_within_deadline, request_deadline

    lock = threading.Lock()
    lock.acquire()
    budget = RequestBudget(BudgetSettings(), deadline_s=0.2)
    started = time.monotonic()
    with request_deadline(budget), pytest.raises(DeadlineExceededError):
        acquire_within_deadline(lock)
    assert time.monotonic() - started < 1.0
    lock.release()
    acquire_within_deadline(lock)  # outside a request: an ordinary wait
    lock.release()
