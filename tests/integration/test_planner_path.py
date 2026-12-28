"""Planned execution end to end on the synthetic snapshot (I2, I5, I8-I12, I14).

The query-contract model is a scripted double (``tests.unit.test_query_planner``); the
corpus, retrieval and database are real. No prose model is configured unless a test sets
one, so answers are extractive.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from config.llm import BudgetSettings
from contracts.answer import Route
from core.planner.engine import EngineDeps, answer_question
from core.planner.prose import ProseUnavailableError
from tests.integration.test_answer_path import _assert_provenance
from tests.unit.test_answer_units import Scripted, _nli
from tests.unit.test_query_planner import FakePlanner, _out

pytestmark = pytest.mark.db

COMPARE = "Compare the hostel procedure and the library lending"
MISSING = "Compare the hostel procedure and the canteen menu"


def _trace(answer: Any) -> Any:
    return answer.trace


def _with(deps: EngineDeps, **changes: Any) -> EngineDeps:
    return dataclasses.replace(deps, **changes)


def _compare_out(a: str, b: str) -> dict[str, Any]:
    return _out(goal="compare", output_type="side_by_side", parts=[{"quote": a}, {"quote": b}])


def test_simple_questions_take_the_fast_path_without_a_planner_call(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner()
    deps = _with(deps, planner=planner)
    for q in ("Give me the link to the library page", "How do I submit form HX101 for the hostel?"):
        answer = answer_question(conn, snapshot, q, deps)
        assert _trace(answer)["planner"]["invoked"] is False
        assert _trace(answer)["llm_calls"] == 0
    assert planner.calls == []


def test_a_comparison_retrieves_each_group_from_the_same_snapshot(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner(_compare_out("hostel procedure", "library lending"))
    answer = answer_question(conn, snapshot, COMPARE, _with(deps, planner=planner))
    trace = _trace(answer)
    assert trace["planner"]["status"] == "used"
    assert trace["plan"]["template"] == "T-COMPARE"
    assert [g["group"] for g in trace["groups"]] == ["g1", "g2"]
    assert all(g["status"] != "missing" for g in trace["groups"])
    assert answer.route is Route.TEXT_EXTRACTIVE
    groups = {s.group for s in answer.sections if s.kind == "excerpt"}
    assert groups == {"g1", "g2"}
    assert all(e.startswith("chunk:") for e in trace["packed"])
    assert answer.snapshot_id == snapshot
    _assert_provenance(conn, snapshot, answer)
    assert trace["llm_calls"] == 1


def test_a_missing_side_is_reported_and_never_presented_as_a_comparison(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner(_compare_out("hostel procedure", "canteen menu"))
    prose = Scripted("The hostel procedure starts with form HX101 [E1].")
    deps = _with(deps, planner=planner, prose=prose, checker=_nli())
    answer = answer_question(conn, snapshot, MISSING, deps)
    status = {g["group"]: g["status"] for g in _trace(answer)["groups"]}
    assert status["g2"] == "missing"
    assert status["g1"] != "missing"
    texts = [s.text for s in answer.sections]
    assert any("not a complete comparison" in t and "canteen menu" in t for t in texts)
    assert prose.calls == 0  # no prose over an incomplete comparison
    assert _trace(answer)["prose"] == "skipped: not every evidence group is established"
    assert not any(s.kind == "excerpt" and s.group == "g2" for s in answer.sections)
    # one bounded corrective retrieval at most per group
    assert _trace(answer)["retrievals"] <= _trace(answer)["plan"]["max_retrievals"]
    _assert_provenance(conn, snapshot, answer)


def test_prose_over_groups_needs_every_group_and_stays_in_the_call_budget(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner(_compare_out("hostel procedure", "library lending"))
    prose = Scripted(
        "The library lends books to JoSAA students [E2].",
        "The library lends books to JoSAA students [E2].",
    )
    deps = _with(deps, planner=planner, prose=prose, checker=_nli())
    answer = answer_question(conn, snapshot, COMPARE, deps)
    assert _trace(answer)["llm_calls"] <= 3
    assert _trace(answer)["planner"]["invoked"] is True
    if answer.route is Route.TEXT_GENERATED:
        assert any(s.kind == "prose" for s in answer.sections)
    _assert_provenance(conn, snapshot, answer)


@pytest.mark.parametrize(
    "failure",
    [
        ProseUnavailableError("request failed: ReadTimeout"),
        ProseUnavailableError("provider returned HTTP 429"),
        "{not json",
    ],
)
def test_planner_failure_falls_back_to_the_rule_contract(built: Any, failure: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, COMPARE, _with(deps, planner=FakePlanner(failure)))
    assert _trace(answer)["planner"]["invoked"] is True
    assert _trace(answer)["planner"]["status"] in ("timeout", "unavailable", "invalid_json")
    assert _trace(answer)["contract"]["origin"] == "rules"
    # the rules decompose the comparison on their own
    assert _trace(answer)["plan"]["template"] == "T-COMPARE"
    assert answer.route in (Route.TEXT_EXTRACTIVE, Route.INSUFFICIENT)


def test_without_a_planner_the_rules_still_plan_the_comparison(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, COMPARE, deps)
    assert _trace(answer)["planner"]["skipped"] == "not configured"
    assert _trace(answer)["plan"]["operators"][0] == "search_text[g1]"
    assert _trace(answer)["llm_calls"] == 0


def test_the_planner_is_skipped_when_the_call_budget_or_deadline_is_short(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner()
    tight = _with(deps, planner=planner, budget=BudgetSettings(max_llm_calls=1))
    answer = answer_question(conn, snapshot, COMPARE, tight)
    assert "LLM call budget" in _trace(answer)["planner"]["skipped"]
    late = _with(
        deps,
        planner=planner,
        settings=deps.settings.model_copy(update={"min_seconds_for_planner": 60.0}),
    )
    answer = answer_question(conn, snapshot, COMPARE, late)
    assert _trace(answer)["planner"]["skipped"] == "request deadline too close"
    assert planner.calls == []


def test_the_planner_timeout_leaves_time_for_the_answer(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner(_compare_out("hostel procedure", "library lending"))
    answer_question(conn, snapshot, COMPARE, _with(deps, planner=planner))
    cfg = deps.settings
    assert planner.calls[0]["timeout"] <= cfg.planner_timeout_s
    assert planner.calls[0]["timeout"] <= cfg.request_deadline_s - cfg.min_seconds_for_prose


def test_planner_escalation_turns_a_text_question_into_abstention(built: Any) -> None:
    conn, snapshot, deps = built
    question = "Compare the hostel procedure and the library lending for scholarship holders"
    out = _compare_out("hostel procedure", "library lending") | {
        "risk_categories": ["eligibility"],
    }
    answer = answer_question(conn, snapshot, question, _with(deps, planner=FakePlanner(out)))
    assert answer.route is Route.ABSTAIN_HIGH_RISK
    assert "eligibility" in answer.risk_categories
    assert not any(s.kind in ("excerpt", "prose") for s in answer.sections)


def test_a_value_comparison_abstains_with_links_for_each_item(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "Compare the hostel fee and the library fee", deps)
    assert answer.route is Route.ABSTAIN_HIGH_RISK
    assert _trace(answer)["plan"]["operators"][:2] == ["search_text[g1]", "search_text[g2]"]
    assert {"fact", "compute"} <= set(_trace(answer)["plan"]["unsupported"])
    assert not any(s.kind in ("excerpt", "prose") for s in answer.sections)
    assert _trace(answer)["llm_calls"] == 0
    _assert_provenance(conn, snapshot, answer)


def test_an_unresolved_follow_up_asks_for_the_full_question(built: Any) -> None:
    conn, snapshot, deps = built
    planner = FakePlanner()
    answer = answer_question(
        conn, snapshot, "what about the PG ones?", _with(deps, planner=planner)
    )
    assert answer.route is Route.INSUFFICIENT
    assert _trace(answer)["plan"]["outcome"] == "clarify"
    assert "search_text" not in _trace(answer)
    assert planner.calls == []


def test_the_trace_records_the_plan_without_raw_model_output(built: Any) -> None:
    conn, snapshot, deps = built
    raw = _compare_out("hostel procedure", "library lending")
    answer = answer_question(conn, snapshot, COMPARE, _with(deps, planner=FakePlanner(raw)))
    trace = _trace(answer)
    for key in ("planner", "contract", "plan", "groups", "llm_calls"):
        assert key in trace
    assert set(trace["planner"]) <= {
        "invoked",
        "reason",
        "model",
        "status",
        "ms",
        "tokens",
        "detail",
        "dropped_constraints",
        "parts_from_rules",
        "skipped",
    }
    assert "aspect_quote" not in str(trace)
