"""Unit tests for the ingest path: identifiers, template removal, chunking, configuration
identity, parse contracts and rank fusion. No database, no models."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config.ingest import ChunkSettings, EmbeddingSettings, ParseSettings
from contracts.parse import BlockDependency, BlockType, ParsedBlock, ParsedDocument
from core.identifiers import extract_identifiers
from core.operators.search_text import rrf
from ingest.chunk import BlockRow, ChunkStats, build_chunks
from ingest.html_template import strip_template

FIXTURES = Path(__file__).parent.parent / "fixtures" / "synthetic"


# -- identifiers ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("course CSPC31 and MA 101", {"CSPC31", "MA101"}),
        ("Ref: NITT/Estt/Unit-II/2025-26/110 dated", {"NITT/ESTT/UNIT-II/2025-26/110", "NITT"}),
        ("B.Tech., M.Sc. and Ph.D. admissions", {"BTECH", "MSC", "PHD"}),
        ("JoSAA and DASA counselling for UG", {"JOSAA", "DASA", "UG"}),
    ],
)
def test_identifiers_are_normalised(text: str, expected: set[str]) -> None:
    assert expected <= set(extract_identifiers(text))


def test_identifiers_skip_years_and_capitalised_headings() -> None:
    assert extract_identifiers("SPECIAL FEE STRUCTURE FOR COVID - 19 (EVEN SEMESTER 2020-21)") == []
    assert "MBA2026" not in extract_identifiers("MBA 2026 fee")
    assert "II" not in extract_identifiers("Unit-II")


def test_identifiers_match_between_query_and_text() -> None:
    assert set(extract_identifiers("what is cspc31?")) == set()  # lower case is FTS's job
    assert set(extract_identifiers("B Tech fee")) & set(extract_identifiers("B.Tech. students"))


# -- HTML template removal --------------------------------------------------------------


def test_template_regions_are_removed_and_content_kept() -> None:
    cleaned = strip_template((FIXTURES / "template_page.html").read_bytes())
    html = cleaned.html.decode()
    for template_text in (
        "Menu Home",
        "Left Nav Link",
        "Footer contact line",
        "Home / Students",
        "Drawer Home",
        "Skip to content",
        "tracking",
    ):
        assert template_text not in html
    for content in ("Hostel Office", "Obtain warden approval", "Breakfast", "not permitted"):
        assert content in html
    assert cleaned.title == "Test Institute - Hostel Office"
    assert cleaned.removed["aside#leftNav"] == 1


# -- chunking ---------------------------------------------------------------------------


def _blocks(spec: list[tuple[str, str, int | None]]) -> list[BlockRow]:
    """(type, text, parent ord) -> rows with block_id = ord + 100."""
    return [
        BlockRow(
            block_id=i + 100,
            ord=i,
            type=t,
            text=text,
            parent_block_id=None if p is None else p + 100,
            page=1,
        )
        for i, (t, text, p) in enumerate(spec)
    ]


def test_chunks_never_cross_headings_and_carry_the_heading_path() -> None:
    blocks = _blocks(
        [
            ("title", "Hostel Rules", None),
            ("heading", "Room change", 0),
            ("paragraph", "Apply to the warden.", 1),
            ("heading", "Mess", 0),
            ("paragraph", "Meals are served daily.", 3),
        ]
    )
    drafts = build_chunks(blocks, [], "Hostel Rules", ChunkSettings())
    assert [d.header for d in drafts] == ["Hostel Rules > Room change", "Hostel Rules > Mess"]
    assert drafts[0].body == "Apply to the warden."
    assert drafts[0].block_ids == (100, 101, 102)  # heading chain linked for provenance


def test_dependency_units_are_packed_whole() -> None:
    words = " ".join(["word"] * 30)
    blocks = _blocks(
        [
            ("heading", "Procedure", None),
            ("paragraph", words, 0),
            *[("list_item", f"step {i} {words}", 0) for i in range(5)],
        ]
    )
    deps = [
        (
            102 + i,
            102,
        )
        for i in range(1, 5)
    ]
    settings = ChunkSettings(target_words=40, max_words=400)
    drafts = build_chunks(blocks, [(a, b) for a, b in deps], "Doc", settings)
    steps = [d for d in drafts if "step 0" in d.body]
    assert len(steps) == 1
    assert all(f"step {i}" in steps[0].body for i in range(5))


def test_large_tables_split_by_rows_with_header_and_footnote_in_every_part() -> None:
    rows = "\n".join(f"| r{i} | {i * 10} |" for i in range(60))
    table = f"| Item | Amount |\n|------|--------|\n{rows}"
    blocks = _blocks(
        [
            ("heading", "Fees", None),
            ("table", table, 0),
            ("footnote", "* Amounts per semester.", 0),
        ]
    )
    stats = ChunkStats()
    settings = ChunkSettings(max_words=100, table_rows_per_part=25)
    drafts = build_chunks(blocks, [(102, 101)], "Fee notice", settings, stats)
    assert len(drafts) == 3
    assert stats.split_tables == 1
    for i, d in enumerate(drafts, 1):
        assert d.body.startswith("| Item | Amount |")
        assert "* Amounts per semester." in d.body
        assert d.header.endswith(f"(table part {i}/3)")


def test_headings_only_page_is_indexed_not_dropped() -> None:
    blocks = _blocks([("title", "Departments", None), ("heading", "Physics", 0)])
    drafts = build_chunks(blocks, [], "Departments", ChunkSettings())
    assert len(drafts) == 1
    assert "Physics" in drafts[0].body


def test_page_furniture_is_not_chunked() -> None:
    blocks = _blocks([("page_header", "Institute letterhead", None), ("paragraph", "Body.", None)])
    drafts = build_chunks(blocks, [], "Doc", ChunkSettings())
    assert [d.body for d in drafts] == ["Body."]


# -- configuration identity -------------------------------------------------------------


def test_parse_config_hash_ignores_runtime_fields_only() -> None:
    base = ParseSettings()
    assert ParseSettings(threads=8).config_hash() == base.config_hash()
    assert ParseSettings(table_mode="fast").config_hash() != base.config_hash()
    assert ParseSettings(min_ocr_score=0.6).config_hash() != base.config_hash()


def test_embedding_identity_excludes_batch_and_device() -> None:
    base = EmbeddingSettings().spec().config_hash()
    assert EmbeddingSettings(batch_size=4, device="cpu").spec().config_hash() == base
    assert EmbeddingSettings(max_input_tokens=512).spec().config_hash() != base


# -- parse contract ---------------------------------------------------------------------


def test_parsed_document_validates_order_parents_and_quality() -> None:
    ok = ParsedBlock(ord=0, type=BlockType.HEADING, level=1, text="A")
    child = ParsedBlock(ord=1, type=BlockType.PARAGRAPH, text="b", parent_ord=0)
    doc = ParsedDocument(media_type="text/html", title=None, blocks=(ok, child), quality="ok")
    assert doc.offsets() == [(0, 1), (3, 4)]
    assert doc.normalized_text == "A\n\nb"
    with pytest.raises(ValidationError):
        ParsedDocument(media_type="text/html", title=None, blocks=(child,), quality="ok")
    with pytest.raises(ValidationError):
        ParsedDocument(media_type="text/html", title=None, blocks=(ok,), quality="quarantined")
    with pytest.raises(ValidationError):
        ParsedDocument(
            media_type="text/html",
            title=None,
            blocks=(ok, child),
            quality="ok",
            dependencies=(BlockDependency(block_ord=1, depends_on_ord=1, kind="step_list"),),
        )


# -- fusion -----------------------------------------------------------------------------


def test_rrf_sums_reciprocal_ranks_and_breaks_ties_by_id() -> None:
    fused = rrf({"fts": [(5, 2.0), (7, 1.0)], "dense": [(7, 0.9), (9, 0.8)]}, rrf_k=60)
    order = [c for c, _, _ in fused]
    assert order[0] == 7  # in both channels
    assert order[1:] == [5, 9]  # equal fused score: lower chunk id first
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert {s.channel for s in fused[0][2]} == {"fts", "dense"}


def test_headers_normalise_whitespace() -> None:
    blocks = _blocks([("heading", "Contact No:\n  0431  Email:", None), ("paragraph", "x", 0)])
    drafts = build_chunks(blocks, [], " Doc\ttitle ", ChunkSettings())
    assert drafts[0].header == "Doc title > Contact No: 0431 Email:"


# -- v3 token-bounded table fragments -------------------------------------------


def _count(header: str, body: str) -> int:
    """A deterministic stand-in for the tokenizer: whitespace tokens of the embedded input."""
    return len(f"{header}\n\n{body}".split())


V3 = ChunkSettings(
    chunker_version="nitt-chunk-v3",
    max_tokens=120,
    token_counter="test@0",  # noqa: S106 - a tokenizer name, not a credential
    table_id_columns=1,
    max_words=10_000,
)


def test_v2_identity_is_unchanged_by_the_optional_v3_fields() -> None:
    params = ChunkSettings().params()
    assert params == {
        "target_words": 220,
        "max_words": 380,
        "table_rows_per_part": 25,
        "skip_types": ["page_header", "page_footer", "picture"],
    }
    assert set(V3.params()) - set(params) == {"max_tokens", "token_counter", "table_id_columns"}


def test_token_bound_needs_a_counter() -> None:
    with pytest.raises(ValueError, match="token counter"):
        build_chunks(_blocks([("paragraph", "x", None)]), [], "Doc", V3)


def test_tables_become_token_bounded_row_fragments_with_context() -> None:
    rows = "\n".join(f"| Programme {i} | {1000 + i} | {2000 + i} |" for i in range(40))
    table = f"| Programme | Tuition | Hostel |\n|---|---|---|\n{rows}"
    blocks = _blocks(
        [
            ("heading", "Fees", None),
            ("caption", "Table 1: Fees per semester", 0),
            ("table", table, 0),
            ("footnote", "* Amounts in rupees.", 0),
        ]
    )
    stats = ChunkStats()
    drafts = build_chunks(blocks, [(103, 102)], "Notice", V3, stats, _count)
    assert len(drafts) > 1
    assert stats.table_fragments == len(drafts)
    assert stats.over_token_limit == 0
    assert stats.column_split_tables == 0
    seen: list[str] = []
    for d in drafts:
        assert _count(d.header, d.body) <= 120
        assert d.body.startswith("Table 1: Fees per semester\n| Programme | Tuition | Hostel |")
        assert d.body.endswith("* Amounts in rupees.")
        assert "(table rows " in d.header
        assert "of 40)" in d.header
        assert 102 in d.block_ids  # every fragment links to the whole table block
        seen += [ln for ln in d.body.splitlines()[2:] if ln.startswith("| Programme ")]
    assert seen == [f"| Programme {i} | {1000 + i} | {2000 + i} |" for i in range(40)]


def test_wide_rows_split_by_columns_keep_the_row_label() -> None:
    months = [f"Month{m}" for m in range(12)]
    head = "| Day | " + " | ".join(months) + " |"
    rows = [
        f"| {d} | " + " | ".join(f"event {d}-{m} with a long description" for m in range(12)) + " |"
        for d in range(1, 4)
    ]
    table = "\n".join([head, "|" + "---|" * 13, *rows])
    blocks = _blocks([("heading", "Calendar", None), ("table", table, 0)])
    stats = ChunkStats()
    drafts = build_chunks(blocks, [], "Cal", V3, stats, _count)
    assert stats.column_split_tables == 1
    assert stats.over_token_limit == 0
    cells: set[tuple[str, str]] = set()
    for d in drafts:
        assert ", columns 1" in d.header
        lines = d.body.splitlines()
        header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
        assert header_cells[0] == "Day"
        for ln in lines[2:]:
            row = [c.strip() for c in ln.strip("|").split("|")]
            cells |= {(row[0], f"{h}:{v}") for h, v in zip(header_cells[1:], row[1:], strict=True)}
    expected = {
        (str(d), f"Month{m}:event {d}-{m} with a long description")
        for d in range(1, 4)
        for m in range(12)
    }
    assert cells == expected  # every value kept with its row label and column header
