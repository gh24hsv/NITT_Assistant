"""Shared high-risk value detection and outbound redaction (I8, I9, I14).

All identifiers below are synthetic: phone numbers use reserved-looking patterns, e-mail
addresses use example.org, and roll numbers are made up.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from config.llm import BudgetSettings
from core.budget import RequestBudget
from core.extract import extract
from core.planner.engine import _heading, _Sources, _verified_prose
from core.planner.prose import evidence_block
from core.planner.understand import understand
from core.redact import redact
from core.risk import Risk, assess
from core.values import HIGH_RISK_KINDS, ValueKind, find_values
from core.verify import high_risk_values, lint_prose
from tests.unit.test_answer_units import _budget, _deps, _item, _settings, budget_role
from workers.llm import GroqProse

PHONE_FORMATS = [
    "+91 (98765) 43210",
    "987-654-3210",
    "98765 43210",
    "9876543210",
    "+91-98765-43210",
    "+919876543210",
    "0431-2503000",
    "(0431) 250 3000",
    "0431 250 3000",
]
SECRETS = ("98765", "43210", "student.one@example.org", "106199001")

# --- one detector, every path ------------------------------------------------------------

HIGH_RISK_SENTENCES = {
    "Processing takes one month.": ValueKind.DURATION,
    "Processing takes 3 weeks.": ValueKind.DURATION,
    "Verification is completed within fifteen working days.": ValueKind.DURATION,
    "Applications close next Monday.": ValueKind.RELATIVE_DATE,
    "Submit the form by tomorrow.": ValueKind.RELATIVE_DATE,
    "Forms are accepted until the end of the month.": ValueKind.RELATIVE_DATE,
    "The fee is 500.": ValueKind.AMOUNT,
    "A caution deposit of 2,500 is refundable.": ValueKind.AMOUNT,
    "Pay Rs. 750 at the counter.": ValueKind.CURRENCY,
    "Candidates need a minimum of 60 percent marks.": ValueKind.ELIGIBILITY_CONDITION,
    "Applicants must have secured at least 6.5 CGPA.": ValueKind.ELIGIBILITY_CONDITION,
    "Candidates aged below 25 years may apply.": ValueKind.ELIGIBILITY_CONDITION,
    "Call the office on 987-654-3210.": ValueKind.PHONE,
    "Write to student.one@example.org for details.": ValueKind.EMAIL,
    "Apply on www.example.org/apply before the deadline.": ValueKind.URL,
    "Office hours are 9.30 am to 5 pm.": ValueKind.TIME_OF_DAY,
    "Payment is due on 15 July 2026.": ValueKind.DATE,
}

SAFE_SENTENCES = [
    "Log in using your provided credentials.",
    "The scholar saves the details and submits the signed copy to the Academic Office.",
    "Step 3: Login and Access",
    "Students register for courses through the department.",
    "Day scholars may use the reading room.",
    "The first year students are guided by faculty advisors.",
]


@pytest.mark.parametrize(("text", "kind"), HIGH_RISK_SENTENCES.items())
def test_high_risk_values_are_blocked_in_prose_and_withheld_from_excerpts(
    text: str, kind: ValueKind
) -> None:
    assert kind in {v.kind for v in find_values(text, HIGH_RISK_KINDS)}
    assert kind.value in high_risk_values(text)
    assert not lint_prose(text).ok


@pytest.mark.parametrize("text", SAFE_SENTENCES)
def test_procedural_text_without_values_is_not_withheld(text: str) -> None:
    assert high_risk_values(text) == ()


def test_bare_numbers_are_prose_violations_but_not_high_risk() -> None:
    assert not lint_prose("Step 3: Login and Access").ok
    assert high_risk_values("Step 3: Login and Access") == ()


def test_extract_withholds_durations_relative_dates_and_contextual_amounts() -> None:
    item = _item(
        1,
        "Transcript processing takes 3 weeks after the application is received.\n"
        "Transcript applications close next Monday at the Transcript Section.\n"
        "The transcript fee is 500 for each transcript application.\n"
        "Transcript applications are submitted at the Transcript Section counter.",
    )
    result = extract(
        "transcript application section",
        [item],
        min_overlap=0.3,
        max_excerpts=4,
        max_chars=500,
    )
    texts = [e.text for e in result.excerpts]
    assert texts == ["Transcript applications are submitted at the Transcript Section counter."]
    assert result.withheld == 3


def test_excerpt_headings_with_high_risk_values_are_hidden() -> None:
    assert _heading("Notice > Transcript > Last date 15 July 2026") is None
    heading = "Procedure > Step 3: Login and Access"
    assert _heading(heading) == heading


@pytest.mark.parametrize(
    "question",
    [
        "How long does transcript processing take?",
        "How many days does degree verification take?",
        "What is the processing time for a bonafide certificate?",
        "Is the fee 500?",
        "Can I submit it tomorrow?",
        "Who is at 987-654-3210?",
    ],
)
def test_questions_asking_for_or_containing_high_risk_values_abstain(question: str) -> None:
    assert assess(understand(question).search_query).risk is Risk.HIGH


@pytest.mark.parametrize(
    "question",
    [
        "CSPC31 syllabus",
        "RECT78 alumni scholarship",
        "How can a graduate obtain an official transcript?",
        "What is the procedure for online evaluation of a PhD thesis?",
    ],
)
def test_identifier_and_procedural_questions_stay_normal_risk(question: str) -> None:
    assert assess(understand(question).search_query).risk is Risk.NORMAL


# --- redaction ---------------------------------------------------------------------------


@pytest.mark.parametrize("phone", PHONE_FORMATS)
def test_phone_formats_are_redacted(phone: str) -> None:
    red = redact(f"Call {phone} for help.")
    assert red.text == "Call [PHONE] for help."
    assert red.counts["phone"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "The fee is 1,25,000 per year.",
        "Submit by 15-07-2026.",
        "Valid for 2024-2025 admissions.",
        "Rooms 101 and 102.",
        "Programme Alpha 12500 4300",
    ],
)
def test_amounts_dates_and_table_numbers_are_not_redacted(text: str) -> None:
    assert redact(text).text == text


def test_evidence_block_redacts_title_heading_and_text() -> None:
    item = _item(
        1,
        "Contact student.one@example.org or 98765 43210; roll 106199001 is listed.",
        header="Contacts > Call +91 (98765) 43210",
    )
    item = item.model_copy(
        update={
            "citation": item.citation.model_copy(update={"title": "Mail student.one@example.org"})
        }
    )
    block = evidence_block([item]).text
    for secret in SECRETS:
        assert secret not in block
    for marker in ("[EMAIL]", "[PHONE]", "[ROLL_NO]"):
        assert marker in block


class Recording:
    """Scripted prose model that records every message it is sent."""

    model_id = "recording"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.sent: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, budget: RequestBudget) -> str:
        budget.acquire(budget_role())
        self.sent.append((system, user))
        return self.replies.pop(0)


def test_every_outbound_attempt_is_redacted_including_retry_feedback() -> None:
    items = [
        _item(
            1,
            "Students apply for a transcript at the Transcript Section. Queries go to "
            "student.one@example.org or 987-654-3210.",
            header="Transcript > Contact +91 (98765) 43210",
        )
    ]
    # The first reply breaks the lint with an invented phone number, which the server
    # quotes back in its retry feedback; the second attempt must not carry it either.
    model = Recording(
        "Call 98765 43210 for a transcript [E1].",
        "Students apply for a transcript at the Transcript Section [E1].",
    )
    trace: dict[str, Any] = {}
    u = understand("how do students apply for a transcript, my roll is 106199001")
    _verified_prose(u, items, _deps(model), _Sources(), trace, _budget())
    assert len(model.sent) == 2
    for system, user in model.sent:
        for secret in SECRETS:
            assert secret not in system
            assert secret not in user
    assert trace["outbound_redactions"]["phone"] >= 1
    logged = json.dumps(trace, default=str)
    for secret in SECRETS:
        assert secret not in logged


def test_prose_echoing_a_redaction_marker_is_rejected() -> None:
    assert any(v.rule == "redaction_marker" for v in lint_prose("Call [PHONE] [E1].").violations)


def test_groq_request_body_is_redacted_at_the_network_boundary() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content.decode()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok [E1]."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://groq.test/v1")
    GroqProse(_settings(), client=client).generate(
        "system with 987-654-3210",
        "user with student.one@example.org, +91 (98765) 43210 and 106199001",
        RequestBudget(BudgetSettings(), 10.0),
    )
    for secret in (*SECRETS, "987-654-3210"):
        assert secret not in seen["body"]
