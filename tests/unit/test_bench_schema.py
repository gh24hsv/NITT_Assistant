"""Benchmark item schema: drafts never become gold implicitly."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from contracts.bench import BenchItem, Split, assert_gold_file

SHA = "b" * 64


def draft(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "item_id": "nqa-0001",
        "question": "How do I obtain a transcript?",
        "query_type": "procedure",
        "risk": "normal",
        "currently_supported": True,
        "answers": [{"kind": "text", "value": "Apply to the academic section with the form."}],
        "evidence": [
            {
                "canonical_url": "https://www.nitt.edu/transcript.pdf",
                "raw_sha256": SHA,
                "locator": {"kind": "pdf_quote", "page": 1, "quote": "Procedure to obtain"},
            }
        ],
        "split_group": "family:transcript",
        "provenance": "unvalidated_draft",
    }
    return base | overrides


def test_a_draft_is_valid_but_not_gold() -> None:
    item = BenchItem.model_validate(draft())
    assert not item.is_gold
    with pytest.raises(ValueError, match="unverified"):
        assert_gold_file([item])


def test_unverified_items_cannot_be_assigned_a_split() -> None:
    with pytest.raises(ValidationError, match="only verified"):
        BenchItem.model_validate(draft(split="dev"))
    assert BenchItem.model_validate(draft(split="dev", verified_by="H")).split is Split.DEV


def test_high_risk_items_are_scored_as_abstention() -> None:
    with pytest.raises(ValidationError, match="abstention"):
        BenchItem.model_validate(draft(risk="high"))
    assert not BenchItem.model_validate(
        draft(risk="high", currently_supported=False)
    ).currently_supported


def test_unanswerable_items_have_no_evidence_or_values() -> None:
    item = BenchItem.model_validate(
        draft(query_type="unanswerable", evidence=[], answers=[{"kind": "none", "value": ""}])
    )
    assert item.query_type == "unanswerable"
    with pytest.raises(ValidationError):
        BenchItem.model_validate(draft(query_type="unanswerable"))


def test_split_groups_cannot_span_dev_and_test() -> None:
    a = BenchItem.model_validate(draft(split="dev", verified_by="H"))
    b = BenchItem.model_validate(draft(item_id="nqa-0002", split="test", verified_by="H"))
    with pytest.raises(ValueError, match="spans dev and test"):
        assert_gold_file([a, b])
