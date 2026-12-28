"""Answer-path units without a database (I8-I11, I14).

The prose generator here is a scripted test double: these tests check what the server does
with model output (lint, provenance, claim support, retry, budget, fallback). They do not
show that a live model produces good prose; that needs the configured Groq key.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from config.answer import AnswerSettings
from config.llm import BudgetSettings, LLMSettings
from contracts.evidence import AnswerState, Citation, EvidenceItem
from contracts.ids import ChunkId, DocVersionId, ParseRevisionId, SnapshotId
from core.budget import RequestBudget
from core.extract import extract
from core.labels import source_label
from core.pack import pack
from core.planner.engine import EngineDeps, _Sources, _verified_prose
from core.planner.prose import ProseUnavailableError, load_prompt, parse_and_check
from core.planner.understand import understand
from core.risk import Risk, assess
from core.temporal import matches, years_in
from core.verify import (
    LexicalSupportChecker,
    NLIChecker,
    Support,
    content_terms,
    high_risk_values,
    premise_windows,
)
from workers.llm import GroqProse

SHA = "a" * 64


def _item(i: int, text: str, doc: int | None = None, header: str = "Doc > Section") -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"chunk:{i}",
        snapshot_id=SnapshotId(7),
        chunk_id=ChunkId(i),
        parse_revision_id=ParseRevisionId(1),
        block_ids=(i,),
        header=header,
        text=text,
        citation=Citation(
            canonical_url=f"https://www.nitt.edu/doc{doc or i}/",
            raw_sha256=SHA,
            doc_version_id=DocVersionId(doc or i),
            first_observed_at=datetime(2026, 12, 5, tzinfo=UTC),
        ),
        answer_state=AnswerState.UNKNOWN,
        unresolved_conditions=("validity_metadata_not_extracted",),
    )


ITEMS = [
    _item(1, "Students apply for a transcript at the Transcript Section with the application."),
    _item(2, "The hostel warden approves room changes after the request form is submitted."),
]


class Scripted:
    """Returns fixed replies in order and takes one budget call per reply."""

    model_id = "scripted"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls = 0

    def generate(self, system: str, user: str, budget: RequestBudget) -> str:
        budget.acquire(budget_role())
        self.calls += 1
        return self.replies.pop(0)


def budget_role() -> Any:
    from config.llm import LLMRole

    return LLMRole.ANSWER


class FakeEntailer:
    """Entails a hypothesis exactly when all its content terms occur in the premise;
    contradicts it when the premise says "not" and the hypothesis does not."""

    name = "fake-nli"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.pairs: list[tuple[str, str]] = []

    def __call__(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if self.fail:
            raise RuntimeError("model crashed")
        self.pairs.extend(pairs)
        out = []
        for premise, hypothesis in pairs:
            if " not " in premise and " not " not in hypothesis:
                out.append({"entailment": 0.0, "neutral": 0.1, "contradiction": 0.9})
            elif content_terms(hypothesis) <= content_terms(premise):
                out.append({"entailment": 0.95, "neutral": 0.05, "contradiction": 0.0})
            else:
                out.append({"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05})
        return out


def _nli(entailer: FakeEntailer | None = None) -> NLIChecker:
    return NLIChecker(
        entailer or FakeEntailer(),
        entailment_threshold=0.8,
        contradiction_threshold=0.5,
        window_chars=200,
    )


def _deps(prose: Any, checker: Any = "nli") -> EngineDeps:
    chosen = _nli() if checker == "nli" else checker
    return EngineDeps(encoder=None, prose=prose, checker=chosen)  # type: ignore[arg-type]


def _budget(seconds: float = 12.0) -> RequestBudget:
    return RequestBudget(BudgetSettings(), seconds)


# --- temporal and understanding ---------------------------------------------------------


def test_years_and_academic_cycles_are_normalised() -> None:
    assert years_in("fees 2024\u201325, 2025-2026 and 2023; not 2024-27") == (
        "2024-25",
        "2025-26",
        "2023",
        "2024",
    )
    assert matches("2025", ("2024-25",))
    assert matches("2025", ("2025-26",))
    assert matches("2024-25", ("2024-25",))
    assert not matches("2024-25", ("2025",))


def test_understanding_redacts_before_anything_else() -> None:
    u = understand("roll 999999999, mail me at a.b@example.org: where is the hostel page?")
    assert "999999999" not in u.question
    assert "a.b@example.org" not in u.question
    assert u.redactions == {"email": 1, "roll_number": 1}
    assert u.navigational
    assert "hostel" in u.link_purpose


def test_risk_v2_identifier_digits_are_not_bare_numbers() -> None:
    assert assess("syllabus of CSPC31").risk is Risk.NORMAL
    assert assess("is 50000 enough").risk is Risk.HIGH
    assert assess("B.Tech fee for 2025-26").risk is Risk.HIGH


# --- excerpts and packing ---------------------------------------------------------------


def test_high_risk_values_are_detected() -> None:
    assert high_risk_values("Pay Rs. 5000 by 15 July 2026") == ("currency", "amount", "date")
    assert high_risk_values("Office hours 9.30 am") == ("time_of_day",)
    assert high_risk_values("Contact dean@nitt.edu") == ("email",)
    assert high_risk_values("Submit the form to the office") == ()


def test_extract_is_verbatim_and_withholds_high_risk_sentences() -> None:
    item = _item(
        3,
        "Students apply for a transcript at the Transcript Section. "
        "The transcript fee is Rs. 1,500 per copy. "
        "Transcripts are posted to the applicant after verification.",
    )
    out = extract(
        "transcript copy for students",
        [item],
        min_overlap=0.5,
        max_excerpts=4,
        max_chars=500,
    )
    assert out.withheld == 1
    assert all(ex.text in item.text for ex in out.excerpts)
    assert not any("1,500" in ex.text for ex in out.excerpts)


def test_pack_keeps_whole_chunks_within_budget_and_per_document_limit() -> None:
    items = [_item(i, "word " * 40, doc=1) for i in range(1, 5)] + [_item(9, "x " * 2000, doc=2)]
    packed = pack(items, token_budget=200, max_per_document=2)
    assert [i.evidence_id for i in packed] == ["chunk:1"]  # identical text deduplicated
    assert all(i.text in {it.text for it in items} for i in packed)


def test_source_label_falls_back_to_the_file_name() -> None:
    url = "https://www.nitt.edu/home/Procedure%20to%20obtain%20Transcript.pdf"
    assert source_label(None, url) == "Procedure to obtain Transcript"
    assert source_label("Hostels", url) == "Hostels"


# --- prose verification -----------------------------------------------------------------


def test_prompt_file_declares_its_version() -> None:
    prompt = load_prompt("answer-v1")
    assert prompt.version == "answer-v1"
    assert "{question}" in prompt.user_template
    assert "{evidence}" in prompt.user_template


def test_parse_and_check_enforces_lint_markers_and_support() -> None:
    checker = LexicalSupportChecker()
    ok = parse_and_check(
        "Students apply for a transcript at the Transcript Section [E1].", ITEMS, checker
    )
    assert ok.sentences[0].text.endswith("Section.")  # no space left where a marker was
    assert [s.evidence for s in ok.sentences] == [(0,)]
    assert not ok.problems
    digits = parse_and_check("The fee is 500 rupees [E1].", ITEMS, checker)
    assert digits.problems
    assert not digits.sentences
    unmarked = parse_and_check("Students apply at the section.", ITEMS, checker)
    assert unmarked.problems
    outside = parse_and_check("Students apply for a transcript [E9].", ITEMS, checker)
    assert outside.problems  # provenance: marker not among the packed evidence
    absent = parse_and_check("The website does not list this [E1].", ITEMS, checker)
    assert absent.problems  # I11
    unsupported = parse_and_check(
        "Library membership requires a laptop deposit agreement [E2].", ITEMS, checker
    )
    assert not unsupported.sentences
    assert unsupported.verdicts[0].support is Support.UNSUPPORTED
    assert parse_and_check("INSUFFICIENT", ITEMS, checker).insufficient


def test_verified_prose_is_cited_by_server_markers() -> None:
    u = understand("how do students apply for a transcript")
    prose = Scripted("Students apply for a transcript at the Transcript Section [E1].")
    trace: dict[str, Any] = {}
    sources = _Sources()
    sections = _verified_prose(u, ITEMS, _deps(prose), sources, trace, _budget())
    assert trace["prose"] == "verified"
    assert trace["llm_calls"] == 1
    assert sections[0].kind == "prose"
    assert sections[0].cites == (1,)
    assert sources.refs()[0].evidence_ids == ("chunk:1",)


def test_lint_failure_reprompts_once_then_falls_back() -> None:
    u = understand("how do students apply for a transcript")
    prose = Scripted("Apply within 30 days [E1].", "Pay 500 at the counter [E1].")
    trace: dict[str, Any] = {}
    assert _verified_prose(u, ITEMS, _deps(prose), _Sources(), trace, _budget()) == []
    assert trace["prose"] == "rejected"
    assert trace["llm_calls"] == 2


def test_budget_caps_calls_at_three_including_retries() -> None:
    budget = RequestBudget(BudgetSettings(), 10.0)
    prose = Scripted("a", "b", "c", "d")
    for _ in range(3):
        prose.generate("s", "u", budget)
    from core.budget import BudgetExhaustedError

    with pytest.raises(BudgetExhaustedError):
        prose.generate("s", "u", budget)


def test_no_prose_model_means_extractive_and_no_calls() -> None:
    trace: dict[str, Any] = {}
    assert (
        _verified_prose(understand("x y z"), ITEMS, _deps(None), _Sources(), trace, _budget()) == []
    )
    assert trace["prose"] == "not_configured"


# --- Groq client (local mock transport; never the network) ------------------------------

KEY = "test-key-value"  # not a credential: a test value for the mock transport


def _settings() -> LLMSettings:
    return LLMSettings(
        NITT_GROQ_API_KEY=SecretStr(KEY),
        base_url="http://groq.test/openai/v1",
        _env_file=None,
    )


def test_groq_request_has_no_tools_and_charges_usage() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok [E1]."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://groq.test/v1")
    prose = GroqProse(_settings(), client=client)
    budget = RequestBudget(BudgetSettings(), 10.0)
    assert prose.generate("system", "user", budget) == "ok [E1]."
    body = seen["body"]
    assert body["model"] == "openai/gpt-oss-120b"
    assert "tools" not in body
    assert "tool_choice" not in body
    assert budget.tokens_used == 150
    assert len(budget.calls) == 1
    assert seen["auth"] == f"Bearer {KEY}"


def test_groq_errors_never_carry_the_key() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"error": KEY})),
        base_url="http://groq.test/v1",
    )
    prose = GroqProse(_settings(), client=client)
    with pytest.raises(ProseUnavailableError) as err:
        prose.generate("s", "u", RequestBudget(BudgetSettings(), 10.0))
    assert KEY not in str(err.value)
    assert "401" in str(err.value)


def test_groq_without_key_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NITT_GROQ_API_KEY", "GROQ_API_KEY"):  # `make` exports .env
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ProseUnavailableError):
        GroqProse(LLMSettings(_env_file=None))


def test_answer_settings_defaults_match_the_spec_budget() -> None:
    cfg = AnswerSettings()
    assert cfg.evidence_token_budget <= 4000  # evidence <= 4k tokens


# --- NLI checker, fail-closed rules and the request deadline -----------------------


def test_nli_checker_distinguishes_entailment_neutral_and_contradiction() -> None:
    checker = _nli()
    item = _item(5, "Room changes are allowed with the warden approval.")
    assert checker.check("Room changes are allowed", [item]).support is Support.SUPPORTED
    assert checker.check("Room changes need a fee", [item]).support is Support.UNSUPPORTED
    neg = _item(6, "Room changes are not allowed during examinations.")
    assert checker.check("Room changes are allowed", [neg]).support is Support.CONTRADICTED


def test_nli_hypothesis_is_the_rendered_claim_and_premises_cover_the_whole_passage() -> None:
    entailer = FakeEntailer()
    long = _item(7, " ".join(f"Sentence number {w} is here." for w in "abcdefghijklmnop"))
    windows = premise_windows(long, 200)
    assert len(windows) > 1
    assert all(w.startswith("Doc > Section: ") for w in windows)
    assert all(len(w) <= 200 for w in windows)
    joined = " ".join(windows)
    assert "Sentence number a" in joined
    assert "Sentence number p" in joined
    _nli(entailer).check("Sentence number p is here.", [long])
    assert {h for _, h in entailer.pairs} == {"Sentence number p is here."}


def test_verifier_failure_falls_back_to_excerpts() -> None:
    u = understand("how do students apply for a transcript")
    prose = Scripted("Students apply for a transcript at the Transcript Section [E1].")
    trace: dict[str, Any] = {}
    deps = _deps(prose, checker=_nli(FakeEntailer(fail=True)))
    assert _verified_prose(u, ITEMS, deps, _Sources(), trace, _budget()) == []
    assert trace["prose"].startswith("unavailable: VerifierUnavailableError")


def test_a_contradicted_claim_rejects_the_whole_prose() -> None:
    items = [_item(8, "Transcripts are not sent by post to applicants.")]
    u = understand("can transcripts be posted")
    prose = Scripted("Transcripts are sent by post to applicants [E1].")
    trace: dict[str, Any] = {}
    assert _verified_prose(u, items, _deps(prose), _Sources(), trace, _budget()) == []
    assert "contradicts" in trace["prose"]


def test_prose_needs_a_claim_checker() -> None:
    prose = Scripted("Students apply for a transcript at the Transcript Section [E1].")
    trace: dict[str, Any] = {}
    deps = _deps(prose, checker=None)
    assert _verified_prose(understand("x y"), ITEMS, deps, _Sources(), trace, _budget()) == []
    assert trace["prose"] == "no_claim_checker"
    assert prose.calls == 0


def test_prose_is_skipped_when_the_request_deadline_is_too_close() -> None:
    prose = Scripted("Students apply for a transcript at the Transcript Section [E1].")
    trace: dict[str, Any] = {}
    deps = _deps(prose)
    assert _verified_prose(understand("x y"), ITEMS, deps, _Sources(), trace, _budget(1.0)) == []
    assert trace["prose"].startswith("skipped")
    assert prose.calls == 0


def test_lexical_checker_kept_only_as_a_comparison_is_still_usable() -> None:
    verdict = LexicalSupportChecker().check("Students apply for a transcript", ITEMS[:1])
    assert verdict.support is Support.SUPPORTED


# --- cross-encoder reranking ---


class FakeReranker:
    name = "fake-rerank@0"

    def __init__(self, scores: list[float] | None = None, fail: bool = False) -> None:
        self.scores = scores
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, passages))
        if self.fail:
            raise RuntimeError("model crashed")
        return self.scores if self.scores is not None else [0.0] * len(passages)


def test_rerank_only_reorders_the_pool_and_records_its_score() -> None:
    from core.operators.search_text import SearchParams, rerank

    pool = [_item(1, "alpha text"), _item(2, "beta text"), _item(3, "gamma text")]
    diag: dict[str, float | int | str] = {}
    out = rerank("q", pool, FakeReranker([0.1, 2.0, 0.5]), SearchParams(), diag)
    assert [it.evidence_id for it in out] == ["chunk:2", "chunk:3", "chunk:1"]
    assert {it.evidence_id for it in out} == {it.evidence_id for it in pool}
    # provenance unchanged; the rerank score is appended, earlier channel scores kept
    for it in out:
        orig = next(p for p in pool if p.evidence_id == it.evidence_id)
        assert it.citation == orig.citation
        assert it.text == orig.text
        assert it.scores[: len(orig.scores)] == orig.scores
        assert it.scores[-1].channel == "rerank"
    assert out[0].scores[-1].rank == 1
    assert out[0].scores[-1].score == 2.0
    assert diag["rerank_model"] == "fake-rerank@0"
    assert diag["rerank_pool"] == 3


def test_rerank_passages_are_header_and_text_clipped() -> None:
    from core.operators.search_text import SearchParams, rerank

    fake = FakeReranker()
    rerank("q", [_item(1, "x" * 50, header="H")], fake, SearchParams(rerank_passage_chars=10), {})
    assert fake.calls == [("q", ["H\nxxxxxxxx"])]


def test_rerank_ties_keep_fused_order() -> None:
    from core.operators.search_text import SearchParams, rerank

    pool = [_item(1, "a"), _item(2, "b"), _item(3, "c")]
    out = rerank("q", pool, FakeReranker([1.0, 1.0, 1.0]), SearchParams(), {})
    assert [it.evidence_id for it in out] == ["chunk:1", "chunk:2", "chunk:3"]


@pytest.mark.parametrize("fake", [FakeReranker(fail=True), FakeReranker([1.0])])
def test_rerank_failure_keeps_fused_order(fake: FakeReranker) -> None:
    from core.operators.search_text import SearchParams, rerank

    pool = [_item(1, "a"), _item(2, "b")]
    diag: dict[str, float | int | str] = {}
    out = rerank("q", pool, fake, SearchParams(), diag)
    assert out == pool
    assert "rerank_error" in diag
    assert "rerank_model" not in diag


def test_procedural_steps_with_middle_dot_bullets_match_by_heading() -> None:
    item = _item(
        1,
        "· Log in using your provided credentials.\n· Open the dashboard window now.",
        header="Procedure for Thesis Online Evaluation System.pdf > Step 3: Login and Access",
    )
    q = "What is the procedure for online evaluation of a PhD thesis?"
    out = extract(q, [item], min_overlap=0.5, max_excerpts=4, max_chars=700, procedural=True)
    assert [e.text for e in out.excerpts] == [
        "· Log in using your provided credentials.",
        "· Open the dashboard window now.",
    ]
    # not procedural: the heading does not count, so the body alone is not enough
    plain = extract(q, [item], min_overlap=0.5, max_excerpts=4, max_chars=700)
    assert plain.excerpts == ()


@pytest.mark.parametrize(
    "text",
    [
        "The processing time for a full transcript is indicated as one month.",
        "The orientation team runs a month\u2011long program.",
        "The orientation team runs a month-long program.",
        "Results are announced within a week.",
        "Apply twice a year.",
    ],
)
def test_lint_rejects_spelled_out_durations(text: str) -> None:
    from core.verify import lint_prose

    result = lint_prose(text)
    assert not result.ok
    assert any(v.rule == "duration" for v in result.violations)


def test_lint_allows_ordinary_articles() -> None:
    from core.verify import lint_prose

    assert lint_prose("Submit a signed copy to the Academic Office.").ok
    assert lint_prose("Each department assigns a faculty member as an advisor.").ok


def test_claim_verification_stops_at_the_request_deadline() -> None:
    from core.budget import request_deadline

    now = [0.0]

    class SlowChecker:
        version = "slow"

        def check(self, claim: str, evidence: list[EvidenceItem]) -> Any:
            now[0] += 13.0  # each check is one long, uninterruptible pass
            return _nli().check(claim, evidence)

    budget = RequestBudget(BudgetSettings(), 12.0, clock=lambda: now[0])
    prose = Scripted(
        "Students apply for a transcript at the Transcript Section [E1]. "
        "The hostel warden approves room changes [E2]."
    )
    trace: dict[str, Any] = {}
    u = understand("how do students apply for a transcript")
    with request_deadline(budget):
        sections = _verified_prose(u, ITEMS, _deps(prose, SlowChecker()), _Sources(), trace, budget)
    assert sections == []
    assert trace["prose"].startswith("unavailable: DeadlineExceededError")
    assert trace["prose_attempts"] == []  # stopped before the second claim was checked


def test_missing_provider_usage_is_charged_conservatively() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
        ),
        base_url="http://groq.test/v1",
    )
    budget = RequestBudget(BudgetSettings(), 10.0)
    GroqProse(_settings(), client=client).generate("s" * 30, "u" * 30, budget)
    assert budget.tokens_used == 20 + 1200  # estimated input plus the full output cap
