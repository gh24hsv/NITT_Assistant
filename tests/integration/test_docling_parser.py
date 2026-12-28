"""The real parser on synthetic documents: Docling with the configured
options (TableFormer ACCURATE, OCR auto) plus the PyMuPDF cross-check. Loads Docling's
locally cached layout and table models once per module (about 30 s); no network."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from config.ingest import ParseSettings
from contracts.parse import BlockType
from ingest.parse import DoclingParser
from ingest.parser_base import ParseFailedError

pytestmark = pytest.mark.models

FIXTURES = Path(__file__).parent.parent / "fixtures" / "synthetic"


@pytest.fixture(scope="module")
def parser() -> DoclingParser:
    return DoclingParser(ParseSettings())


def _pdf() -> bytes:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Synthetic Fee Notice", fontsize=20, fontname="helv")
    page.insert_text(
        (72, 120), "All amounts below are synthetic test values per semester.", fontsize=11
    )
    rows = [
        ("Programme", "Tuition", "Hostel"),
        ("Alpha", "12500", "4300"),
        ("Beta", "15750", "4300"),
        ("Gamma", "18200", "5100"),
    ]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            x, y = 72 + c * 150, 160 + r * 24
            rect = pymupdf.Rect(x, y, x + 150, y + 24)  # type: ignore[no-untyped-call]
            page.draw_rect(rect, width=0.8)
            page.insert_text((x + 6, y + 16), cell, fontsize=10)
    second = doc.new_page(width=595, height=842)
    second.insert_text((72, 80), "Refund Rules", fontsize=16, fontname="helv")
    second.insert_text((72, 120), "Refunds are processed within one synthetic month.", fontsize=11)
    data: bytes = doc.tobytes()  # type: ignore[no-untyped-call]
    return data


def test_html_template_removed_and_structure_kept(parser: DoclingParser) -> None:
    doc = parser.parse((FIXTURES / "template_page.html").read_bytes(), "text/html")
    text = doc.normalized_text
    assert doc.quality == "ok"
    assert doc.title == "Test Institute - Hostel Office"
    assert "Menu Home" not in text
    assert "Footer contact line" not in text
    assert "Obtain warden approval" in text
    headings = [b for b in doc.blocks if b.type in (BlockType.TITLE, BlockType.HEADING)]
    # Docling emits <title> as the first title block, then the page's own headings
    assert [h.text for h in headings] == [
        "Test Institute - Hostel Office",
        "Hostel Office",
        "Procedure for room change",
        "Mess timings",
    ]
    table = next(b for b in doc.blocks if b.type is BlockType.TABLE)
    assert (table.attrs["rows"], table.attrs["cols"]) == (3, 2)
    kinds = {d.kind for d in doc.dependencies}
    assert {"step_list", "condition_exception"} <= kinds
    step = next(b for b in doc.blocks if "warden approval" in b.text)
    assert doc.blocks[step.parent_ord or 0].text == "Procedure for room change"
    assert doc.diagnostics["template_removed"]["footer#page-footer"] == 1


def test_pdf_pages_boxes_tables_and_cross_check(parser: DoclingParser) -> None:
    doc = parser.parse(_pdf(), "application/pdf")
    assert doc.quality == "ok", doc.quality_reasons
    assert doc.diagnostics["pages"] == 2
    assert doc.diagnostics["pages_without_text_layer"] == []
    assert {b.page for b in doc.blocks} == {1, 2}
    for b in doc.blocks:
        assert b.bbox is not None
        left, top, right, bottom = b.bbox
        assert 0 <= left < right <= 595
        assert 0 <= top < bottom <= 842  # top-left origin
    assert "Refunds are processed" in doc.normalized_text
    tables = [b for b in doc.blocks if b.type is BlockType.TABLE]
    assert len(tables) == 1
    check = tables[0].attrs["cross_check"]
    assert check["text_layer"] is True
    assert check["numbers"] >= 6
    assert check["matched"] == check["numbers"]
    assert tables[0].attrs["cols"] == 3
    assert "15750" in tables[0].text


def test_unreadable_and_unsupported_input_fail_explicitly(parser: DoclingParser) -> None:
    with pytest.raises(ParseFailedError):
        parser.parse(b"%PDF-1.4 not really a pdf", "application/pdf")
    with pytest.raises(ParseFailedError, match="unsupported media type"):
        parser.parse(b"x", "application/zip")
