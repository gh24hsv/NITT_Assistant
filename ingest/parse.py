"""Parse raw HTML and PDF into the typed block representation.

* PDF: Docling (layout model, TableFormer ACCURATE, OCR of pages without a usable text
  layer). PyMuPDF is the independent second extractor: every table's numbers are checked
  against the page's text layer, and pages without a text layer are counted.
* HTML: known template regions are removed (``ingest.html_template``), then Docling's HTML
  backend builds the same block model (no pages or boxes).

One ``DoclingParser`` keeps its converter warm across documents. A document either yields a
``ParsedDocument`` (``ok`` or ``quarantined`` with reasons) or raises ``ParseFailedError``; the
caller records both. Known limitations of this parser version are listed per document in
``diagnostics["limitations"]`` rather than hidden.
"""

from __future__ import annotations

import io
import itertools
import math
import re
import time
from collections.abc import Iterator
from typing import Any

import pymupdf
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.text import ListItem, SectionHeaderItem, TextItem

from config.ingest import ParseSettings
from contracts.parse import BlockDependency, BlockType, ParsedBlock, ParsedDocument
from ingest.html_template import strip_template
from ingest.parser_base import ParseFailedError, parser_identity

PDF = "application/pdf"
HTML = "text/html"

_LABEL_TO_TYPE = {
    "title": BlockType.TITLE,
    "section_header": BlockType.HEADING,
    "text": BlockType.PARAGRAPH,
    "paragraph": BlockType.PARAGRAPH,
    "list_item": BlockType.LIST_ITEM,
    "table": BlockType.TABLE,
    "caption": BlockType.CAPTION,
    "footnote": BlockType.FOOTNOTE,
    "code": BlockType.CODE,
    "formula": BlockType.FORMULA,
    "picture": BlockType.PICTURE,
    "chart": BlockType.PICTURE,
    "page_header": BlockType.PAGE_HEADER,
    "page_footer": BlockType.PAGE_FOOTER,
}
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CONDITION_START = re.compile(
    r"^\W*(?:however|provided(?: that| further)?|except|unless|notwithstanding|subject to|"
    r"in such cases?|in case of|but)\b",
    re.IGNORECASE,
)
_NO_TEXT_LAYER_CHARS = 50  # pages with fewer extractable characters count as image-only


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUMBER.findall(text) if len(n.replace(",", "")) >= 2]


def _finite(value: Any) -> float | None:
    return (
        round(float(value), 4) if isinstance(value, int | float) and math.isfinite(value) else None
    )


class DoclingParser:
    def __init__(self, settings: ParseSettings) -> None:
        self.settings = settings
        self.name, self.version, self.config_hash = parser_identity(settings)
        opts = PdfPipelineOptions()
        opts.do_ocr = settings.ocr == "auto"
        opts.do_table_structure = True
        opts.table_structure_options = TableStructureOptions(
            mode=(
                TableFormerMode.ACCURATE
                if settings.table_mode == "accurate"
                else TableFormerMode.FAST
            ),
            do_cell_matching=settings.do_cell_matching,
        )
        opts.accelerator_options = AcceleratorOptions(
            num_threads=settings.threads, device=AcceleratorDevice(settings.device)
        )
        self._converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.HTML],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
        )

    def warm_up(self) -> None:
        """Load the PDF models once (about 10 s cached); later documents reuse them."""
        self._converter.initialize_pipeline(InputFormat.PDF)

    # -- entry point ------------------------------------------------------------------

    def parse(self, data: bytes, media_type: str) -> ParsedDocument:
        started = time.perf_counter()
        if media_type == PDF:
            doc, diagnostics, page_text = self._convert_pdf(data)
            title = None
        elif media_type == HTML:
            cleaned = strip_template(data)
            doc, diagnostics = self._convert(cleaned.html, "page.html")
            diagnostics["template_removed"] = cleaned.removed
            diagnostics["template_version"] = self.settings.html_template_version
            page_text = {}
            title = cleaned.title
        else:
            raise ParseFailedError(f"unsupported media type {media_type!r}")
        blocks, deps, item_stats = _blocks(doc, page_text)
        if title is None:
            title = next((b.text for b in blocks if b.type is BlockType.TITLE), None)
        diagnostics.update(item_stats)
        diagnostics["seconds"] = round(time.perf_counter() - started, 2)
        reasons = self._quality(blocks, diagnostics, media_type)
        diagnostics["limitations"] = _limitations(blocks, diagnostics)
        return ParsedDocument(
            media_type=media_type,
            title=title,
            blocks=tuple(blocks),
            dependencies=tuple(deps),
            quality="quarantined" if reasons else "ok",
            quality_reasons=tuple(reasons),
            diagnostics=diagnostics,
        )

    # -- conversion -------------------------------------------------------------------

    def _convert(self, data: bytes, name: str) -> tuple[DoclingDocument, dict[str, Any]]:
        try:
            result = self._converter.convert(
                DocumentStream(name=name, stream=io.BytesIO(data)), raises_on_error=False
            )
        except Exception as exc:  # converter crash: recorded by the caller as a failure
            raise ParseFailedError(f"docling raised {type(exc).__name__}: {exc}") from exc
        errors = [str(e.error_message)[:300] for e in result.errors]
        if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            raise ParseFailedError(f"docling status {result.status.value}: {errors[:3]}")
        conf = result.confidence
        diagnostics: dict[str, Any] = {
            "docling_status": result.status.value,
            "docling_errors": errors,
            "confidence": {
                "parse": _finite(conf.parse_score),
                "layout": _finite(conf.layout_score),
                "table": _finite(conf.table_score),
                "ocr": _finite(conf.ocr_score),
                "mean_grade": str(conf.mean_grade.value),
            },
        }
        return result.document, diagnostics

    def _convert_pdf(self, data: bytes) -> tuple[DoclingDocument, dict[str, Any], dict[int, str]]:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:  # type: ignore[no-untyped-call]
                page_text = {i + 1: page.get_text() for i, page in enumerate(pdf)}
        except Exception as exc:
            raise ParseFailedError(f"pymupdf cannot open the PDF: {exc}") from exc
        if not page_text:
            raise ParseFailedError("PDF has no pages")
        doc, diagnostics = self._convert(data, "document.pdf")
        no_layer = [p for p, t in page_text.items() if len(t.strip()) < _NO_TEXT_LAYER_CHARS]
        diagnostics["pages"] = len(page_text)
        diagnostics["pages_without_text_layer"] = no_layer
        diagnostics["text_layer_chars"] = sum(len(t.strip()) for t in page_text.values())
        return doc, diagnostics, page_text

    # -- quality ----------------------------------------------------------------------

    def _quality(
        self, blocks: list[ParsedBlock], diagnostics: dict[str, Any], media_type: str
    ) -> list[str]:
        s = self.settings
        reasons = []
        content = sum(
            len(b.text)
            for b in blocks
            if b.type not in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER)
        )
        diagnostics["content_chars"] = content
        if content < s.min_chars_total:
            reasons.append("low_text_yield")
        if media_type == PDF:
            pages = diagnostics["pages"]
            if content / pages < s.min_chars_per_page:
                reasons.append("low_text_yield_per_page")
            ocr = diagnostics["confidence"]["ocr"]
            if (
                diagnostics["pages_without_text_layer"]
                and ocr is not None
                and ocr < s.min_ocr_score
            ):
                reasons.append("low_ocr_confidence")
            for b in blocks:
                check = b.attrs.get("cross_check")
                if (
                    check
                    and check["text_layer"]
                    and check["numbers"] >= s.min_table_numbers_for_check
                    and check["matched"] / check["numbers"] < s.min_table_digit_agreement
                ):
                    reasons.append("table_digit_disagreement")
                    break
        if diagnostics.get("docling_status") == ConversionStatus.PARTIAL_SUCCESS.value:
            reasons.append("partial_conversion")
        return reasons


# -- mapping Docling items to blocks ----------------------------------------------------


def _iter_items(doc: DoclingDocument) -> Iterator[DocItem]:
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    for item, _depth in doc.iterate_items(included_content_layers=layers):
        if isinstance(item, DocItem):
            yield item


def _table_text(item: TableItem, doc: DoclingDocument) -> str:
    return item.export_to_markdown(doc).strip()


def _cross_check(item: TableItem, pages: list[int], page_text: dict[int, str]) -> dict[str, Any]:
    cells = [n for c in item.data.table_cells for n in _numbers(c.text)]
    layer = " ".join(page_text.get(p, "") for p in pages)
    has_layer = len(layer.strip()) >= _NO_TEXT_LAYER_CHARS
    available = set(_numbers(layer))
    return {
        "extractor": "pymupdf",
        "text_layer": has_layer,
        "numbers": len(cells),
        "matched": sum(n in available for n in cells) if has_layer else 0,
    }


def _blocks(
    doc: DoclingDocument, page_text: dict[int, str]
) -> tuple[list[ParsedBlock], list[BlockDependency], dict[str, Any]]:
    blocks: list[ParsedBlock] = []
    deps: list[BlockDependency] = []
    heading_stack: list[tuple[int, int]] = []  # (level, ord)
    ref_to_ord: dict[str, int] = {}
    table_footnote_refs: list[tuple[int, list[str]]] = []
    pictures_without_text = 0
    list_run: list[int] = []  # ords of the current run of enumerated list items
    previous_content: int | None = None

    for item in _iter_items(doc):
        label = str(item.label.value)
        btype = _LABEL_TO_TYPE.get(label, BlockType.OTHER)
        attrs: dict[str, Any] = {"source_label": label}
        if isinstance(item, TableItem):
            text = _table_text(item, doc)
            cells = item.data.table_cells
            attrs.update(
                rows=item.data.num_rows,
                cols=item.data.num_cols,
                header_rows=len({c.start_row_offset_idx for c in cells if c.column_header}),
                spanning_cells=sum(1 for c in cells if c.row_span > 1 or c.col_span > 1),
                caption=item.caption_text(doc) or None,
            )
            table_footnote_refs.append((len(blocks), [r.cref for r in item.footnotes]))
        elif isinstance(item, PictureItem):
            text = item.caption_text(doc) or ""
            if not text:
                pictures_without_text += 1
                continue
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if isinstance(item, ListItem):
                attrs.update(enumerated=item.enumerated, marker=item.marker)
        else:
            continue
        if not text:
            continue

        pages = sorted({p.page_no for p in item.prov})
        page = pages[0] if pages else None
        bbox = None
        if item.prov:
            prov = item.prov[0]
            height = doc.pages[prov.page_no].size.height if prov.page_no in doc.pages else None
            box = prov.bbox.to_top_left_origin(height) if height else prov.bbox
            bbox = (round(box.l, 1), round(box.t, 1), round(box.r, 1), round(box.b, 1))
        if len(pages) > 1:
            attrs["pages"] = pages
        if isinstance(item, TableItem) and page_text:
            attrs["cross_check"] = _cross_check(item, pages, page_text)
        if page is not None and page in page_text:
            attrs["ocr"] = len(page_text[page].strip()) < _NO_TEXT_LAYER_CHARS

        ord_ = len(blocks)
        level: int | None = None
        if btype is BlockType.TITLE:
            level = 0
        elif btype is BlockType.HEADING:
            level = item.level if isinstance(item, SectionHeaderItem) else 1
        if level is not None:
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
        parent = heading_stack[-1][1] if heading_stack else None
        blocks.append(
            ParsedBlock(
                ord=ord_,
                type=btype,
                level=level,
                text=text,
                page=page,
                bbox=bbox,
                parent_ord=parent,
                attrs=attrs,
            )
        )
        ref_to_ord[item.self_ref] = ord_
        if level is not None:
            heading_stack.append((level, ord_))

        # step lists: consecutive enumerated items under one heading stay together
        if btype is BlockType.LIST_ITEM and attrs.get("enumerated"):
            if list_run and blocks[list_run[0]].parent_ord == parent:
                deps.append(
                    BlockDependency(block_ord=ord_, depends_on_ord=list_run[0], kind="step_list")
                )
                list_run.append(ord_)
            else:
                list_run = [ord_]
        elif btype not in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER):
            list_run = []
        # condition/exception sentences depend on the statement they qualify
        if (
            btype in (BlockType.PARAGRAPH, BlockType.LIST_ITEM)
            and previous_content is not None
            and blocks[previous_content].parent_ord == parent
            and _CONDITION_START.match(text)
        ):
            deps.append(
                BlockDependency(
                    block_ord=ord_, depends_on_ord=previous_content, kind="condition_exception"
                )
            )
        if btype in (BlockType.HEADING, BlockType.TITLE):
            previous_content = None
        elif btype not in (BlockType.PAGE_HEADER, BlockType.PAGE_FOOTER):
            previous_content = ord_

    # table footnotes: Docling's explicit references, else a footnote right after a table
    linked = {(d.block_ord, d.depends_on_ord) for d in deps}
    for table_ord, refs in table_footnote_refs:
        footnotes = [ref_to_ord[r] for r in refs if r in ref_to_ord]
        nxt = table_ord + 1
        if not footnotes and nxt < len(blocks) and blocks[nxt].type is BlockType.FOOTNOTE:
            footnotes = [nxt]
        for f in footnotes:
            if f != table_ord and (f, table_ord) not in linked:
                deps.append(
                    BlockDependency(block_ord=f, depends_on_ord=table_ord, kind="table_footnote")
                )
    stats = {
        "blocks": len(blocks),
        "tables": sum(1 for b in blocks if b.type is BlockType.TABLE),
        "headings": sum(1 for b in blocks if b.type in (BlockType.HEADING, BlockType.TITLE)),
        "pictures_without_text": pictures_without_text,
        "dependencies": {
            k: sum(1 for d in deps if d.kind == k)
            for k in ("step_list", "condition_exception", "table_footnote")
        },
    }
    return blocks, deps, stats


def _limitations(blocks: list[ParsedBlock], diagnostics: dict[str, Any]) -> list[str]:
    """Known gaps of this parser version, stated per document."""
    out = []
    tables = [b for b in blocks if b.type is BlockType.TABLE]
    if any(b.attrs.get("header_rows", 0) > 1 for b in tables):
        out.append("multi_row_headers_flattened_in_text")
    if any(b.attrs.get("spanning_cells", 0) for b in tables):
        out.append("merged_cells_not_expanded_to_dimensions")
    if any(b.attrs.get("pages") for b in tables) or _adjacent_page_tables(tables):
        out.append("cross_page_tables_not_stitched")
    if any(b.type is BlockType.FOOTNOTE for b in blocks) and tables:
        out.append("footnotes_linked_to_tables_not_cells")
    if any(b.attrs.get("ocr") for b in tables):
        out.append("ocr_tables_without_second_extractor")
    if diagnostics.get("pictures_without_text"):
        out.append("pictures_without_text_not_indexed")
    if any(b.attrs.get("ocr") for b in blocks):
        out.append("ocr_text_unverified")
    return out


def _adjacent_page_tables(tables: list[ParsedBlock]) -> bool:
    return any(
        a.page is not None and b.page == a.page + 1 and a.attrs.get("cols") == b.attrs.get("cols")
        for a, b in itertools.pairwise(tables)
    )
