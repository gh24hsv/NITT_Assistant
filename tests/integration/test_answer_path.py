"""The online answer path end to end on the synthetic snapshot (I2, I8-I11, I14).

Builds the synthetic corpus with the ingest pipeline (real PostgreSQL, deterministic test
parser and encoder), then answers questions through ``answer_question``. No prose model is
configured, so the text path is extractive; prose verification is unit-tested separately.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from contracts.answer import Route
from contracts.ids import SnapshotId
from core.planner.engine import EngineDeps, answer_question
from core.representation import get_representation, snapshot_chunk_ids

pytestmark = pytest.mark.db


def _assert_provenance(conn: Any, snapshot: SnapshotId, answer: Any) -> None:
    """Every citation resolves to evidence of the pinned snapshot and to its source URL."""
    allowed = {f"chunk:{c}" for c in snapshot_chunk_ids(conn, get_representation(conn, snapshot))}
    markers = {s.marker for s in answer.sources}
    for section in answer.sections:
        assert set(section.cites) <= markers
    for src in answer.sources:
        assert set(src.evidence_ids) <= allowed
        row = conn.execute(
            "SELECT s.canonical_url, dv.raw_sha256 FROM document_version dv"
            " JOIN source s ON s.source_id = dv.source_id WHERE dv.doc_version_id = %s",
            (src.doc_version_id,),
        ).fetchone()
        assert (src.url, src.raw_sha256) == (row[0], row[1])


def test_navigational_question_returns_snapshot_links_without_llm(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "Give me the link to the library page", deps)
    assert answer.route is Route.NAVIGATE
    assert answer.trace["llm_calls"] == 0
    assert {s.url for s in answer.sources} <= {
        "https://www.nitt.edu/library/",
        "https://nitt.edu/library/",
    }
    assert any(s.kind == "link" for s in answer.sections)
    _assert_provenance(conn, snapshot, answer)


def test_procedural_question_gets_verbatim_cited_excerpts(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "How do I submit form HX101 for the hostel?", deps)
    assert answer.route is Route.TEXT_EXTRACTIVE
    excerpts = [s for s in answer.sections if s.kind == "excerpt"]
    assert excerpts
    assert "Submit form HX101 to the warden" in excerpts[0].text
    hostel = next(s for s in answer.sources if s.url == "https://www.nitt.edu/hostel/")
    assert excerpts[0].cites == (hostel.marker,)
    # verbatim: every excerpt line occurs in the cited evidence text
    texts = conn.execute(
        "SELECT body FROM chunk WHERE 'chunk:' || chunk_id = ANY(%s)",
        (list(hostel.evidence_ids),),
    ).fetchall()
    for line in excerpts[0].text.splitlines():
        assert any(line in t[0] for t in texts)
    assert any("Applicability not verified" in s.text for s in answer.sections)
    _assert_provenance(conn, snapshot, answer)


def test_high_risk_question_abstains_without_values(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "How much is the hostel fee to pay?", deps)
    assert answer.route is Route.ABSTAIN_HIGH_RISK
    assert "fee" in answer.risk_categories
    assert all(s.kind in ("notice", "link") for s in answer.sections)
    assert not any("counter" in s.text for s in answer.sections)
    _assert_provenance(conn, snapshot, answer)


def test_unindexed_question_says_not_found_in_what_is_indexed(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "zzqx swimming pool qqvv", deps)
    assert answer.route is Route.INSUFFICIENT
    text = " ".join(s.text for s in answer.sections)
    assert "in the sources I index" in text
    assert "website does not" not in text.lower()  # I11


def test_identifiers_are_redacted_before_any_processing(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(
        conn, snapshot, "My roll number is 999999999, how do I submit the warden form?", deps
    )
    assert "999999999" not in answer.question_redacted
    assert "999999999" not in str(answer.trace)
    assert answer.trace["redactions"] == {"roll_number": 1}


def test_bootstrap_snapshot_without_representation_is_an_error_not_not_found(
    built: Any,
) -> None:
    conn, _, deps = built
    answer = answer_question(conn, SnapshotId(1), "How do I submit the warden form?", deps)
    assert answer.route is Route.ERROR


class _RecordingReranker:
    """Reverses the fused order, so its effect on the result is visible."""

    name = "reverse@0"

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        return [float(i) for i in range(len(passages))]


def test_text_path_reranks_within_the_fused_eligible_pool(built: Any) -> None:
    conn, snapshot, deps = built
    from dataclasses import replace

    from core.operators.search_text import SearchParams, search_text

    fused = search_text(
        conn, snapshot, "warden form", encoder=deps.encoder, params=SearchParams(k=30)
    )
    reranker = _RecordingReranker()
    reranked = search_text(
        conn,
        snapshot,
        "warden form",
        encoder=deps.encoder,
        params=SearchParams(k=30, rerank_pool=30),
        reranker=reranker,
    )
    assert reranker.calls == 1
    assert [i.evidence_id for i in reranked.items] == [i.evidence_id for i in reversed(fused.items)]
    assert "rerank_ms" in reranked.diagnostics
    allowed = set(snapshot_chunk_ids(conn, get_representation(conn, snapshot)))
    assert all(i.chunk_id in allowed for i in reranked.items)

    deps_r = replace(deps, reranker=_RecordingReranker())
    answer = answer_question(conn, snapshot, "How do I submit form HX101 for the hostel?", deps_r)
    assert deps_r.reranker.calls == 1
    assert "rerank_ms" in answer.trace["search_text"]  # type: ignore[operator]
    _assert_provenance(conn, snapshot, answer)


def test_navigation_and_high_risk_paths_skip_the_reranker(built: Any) -> None:
    conn, snapshot, deps = built
    from dataclasses import replace

    deps_r = replace(deps, reranker=_RecordingReranker())
    nav = answer_question(conn, snapshot, "Give me the link to the library page", deps_r)
    risky = answer_question(conn, snapshot, "How much is the hostel fee to pay?", deps_r)
    assert nav.route is Route.NAVIGATE
    assert risky.route is Route.ABSTAIN_HIGH_RISK
    assert deps_r.reranker.calls == 0


def test_year_ordering_note_only_claims_a_match_that_exists(built: Any) -> None:
    conn, snapshot, deps = built
    answer = answer_question(conn, snapshot, "How much is the hostel fee for 2031-32?", deps)
    assert answer.route is Route.ABSTAIN_HIGH_RISK
    notes = " ".join(s.text for s in answer.sections if s.kind == "notice")
    assert answer.sources
    assert "none of them names 2031-32" in notes
    assert "are listed first" not in notes


class _SlowEncoder:
    """Outlasts the request deadline, as a long wait for a shared model would."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.config_hash = inner.config_hash

    def encode_query(self, query: str) -> list[float]:
        from core.budget import check_deadline

        time.sleep(0.2)
        check_deadline("query encoding")
        result: list[float] = self._inner.encode_query(query)
        return result


def test_a_request_past_its_deadline_returns_a_timeout_answer(built: Any) -> None:
    conn, snapshot, deps = built
    settings = deps.settings.model_copy(update={"request_deadline_s": 0.1})
    slow = EngineDeps(encoder=_SlowEncoder(deps.encoder), settings=settings)
    answer = answer_question(conn, snapshot, "How do students apply for a transcript?", slow)
    assert answer.route is Route.ERROR
    assert "took too long" in answer.sections[0].text
    assert "DeadlineExceededError" in str(answer.trace["error"])


def test_each_sql_statement_is_bounded_by_the_request_deadline(built: Any) -> None:
    conn, snapshot, deps = built
    answer_question(conn, snapshot, "Link to the hostels page", deps)
    timeout = conn.execute("SHOW statement_timeout").fetchone()[0]
    assert timeout.endswith("ms")
    assert 0 < int(timeout.removesuffix("ms")) <= 12_000
