"""Ingest configuration: parser, chunker and embedder.

Each settings object has an ``identity()``: the fields that change the derived rows. Its
hash keys the derived rows (``parse_revision.config_hash``, ``chunking_config.params``,
``embedding_config.config_hash``), so a changed setting produces new rows and never
overwrites existing ones. Runtime-only fields (threads, batch size, device for embedding)
are excluded from identity and recorded in ``ingest_event.detail`` instead.

Quarantine thresholds are SHOULD defaults, tuned on measured parses, not on gold.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.representation import EmbeddingSpec


def stable_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ParseSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    impl_version: str = "nitt-parse-v1"  # bump when the mapping code changes output
    html_template_version: str = "nitt-template-v1"
    table_mode: Literal["accurate", "fast"] = (
        "accurate"  # FAST changed cell counts on 2 of 3 fee tables
    )
    do_cell_matching: bool = True
    ocr: Literal["auto", "off"] = "auto"  # Docling default: OCR pages without a usable layer
    device: Literal["auto", "cpu", "mps"] = "auto"
    threads: int = Field(default=4, ge=1)  # runtime only; 8 threads measured no faster
    # Quarantine: low text yield, inconsistent tables, low OCR confidence.
    min_chars_total: int = 40
    min_chars_per_page: float = 30.0
    min_table_digit_agreement: float = 0.9  # table numbers found in the PyMuPDF text layer
    min_table_numbers_for_check: int = 5
    min_ocr_score: float = 0.5  # Docling confidence report, OCR'd documents only

    def identity(self) -> dict[str, Any]:
        return self.model_dump(exclude={"threads"})

    def config_hash(self) -> str:
        return stable_hash(self.identity())


class ChunkSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunker_version: str = "nitt-chunk-v2"  # v2: whitespace-normalised headers
    target_words: int = Field(default=220, gt=0)  # close a chunk after this many words
    max_words: int = Field(default=380, gt=0)  # hard limit except for one indivisible unit
    table_rows_per_part: int = Field(default=25, gt=0)  # large tables split by rows
    skip_types: tuple[str, ...] = ("page_header", "page_footer", "picture")
    # v3 token bound. None keeps v2 behaviour and v2's identity: unset fields are
    # left out of params(), so existing v2 chunking configs keep their rows.
    max_tokens: int | None = Field(default=None, gt=0)  # header + body as embedded
    token_counter: str | None = None  # "<model_id>@<revision>" of the tokenizer counting them
    table_id_columns: int | None = Field(default=None, ge=0)  # repeated in column splits

    def params(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"chunker_version"}, exclude_none=True)


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = "BAAI/bge-m3"
    # Hugging Face commit of the weights used; verified at load time.
    model_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    dims: int = 1024
    normalized: bool = True
    max_input_tokens: int = 1024
    input_template: str = "{header}\n\n{body}"
    pooling: Literal["cls"] = "cls"
    # Runtime only (not part of the vectors' identity).
    batch_size: int = Field(default=16, gt=0)
    device: Literal["auto", "cpu", "mps"] = "auto"

    def spec(self) -> EmbeddingSpec:
        return EmbeddingSpec(
            model_id=self.model_id,
            model_revision=self.model_revision,
            dims=self.dims,
            normalized=self.normalized,
            max_input_tokens=self.max_input_tokens,
            input_template=self.input_template,
            params={"pooling": self.pooling},
        )


def chunk_v3(embedding: EmbeddingSettings) -> ChunkSettings:
    """v3: v2 plus a token bound equal to the embedder's input limit."""
    return ChunkSettings(
        chunker_version="nitt-chunk-v3",
        max_tokens=embedding.max_input_tokens,
        token_counter=f"{embedding.model_id}@{embedding.model_revision}",
        table_id_columns=1,
    )


class IngestSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    parse: ParseSettings = ParseSettings()
    chunk: ChunkSettings = ChunkSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    # Recrawl scheduling is not built yet; this only fills source.max_interval.
    default_max_interval_days: int = 30
    # Snapshot validation.
    max_coverage_drop: float = 0.02
    max_quarantine_fraction: float = 0.25  # SHOULD default
