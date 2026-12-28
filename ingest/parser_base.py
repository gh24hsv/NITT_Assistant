"""Parser protocol, failure type and identity, importable without loading Docling.

``parse_revision`` rows are keyed by ``(parser, parser_version, config_hash)``; later stages
use ``parser_identity`` to find the revisions the current configuration produced.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Protocol

from config.ingest import ParseSettings
from contracts.parse import ParsedDocument


class ParseFailedError(Exception):
    """The document could not be parsed at all; recorded as a failed outcome."""


class Parser(Protocol):
    name: str
    version: str
    config_hash: str

    def parse(self, data: bytes, media_type: str) -> ParsedDocument: ...


PARSER_NAME = "docling"


def parser_version(settings: ParseSettings) -> str:
    return (
        f"docling-{version('docling')}+core-{version('docling-core')}"
        f"+models-{version('docling-ibm-models')}+pymupdf-{version('pymupdf')}"
        f"+{settings.impl_version}"
    )


def parser_identity(settings: ParseSettings) -> tuple[str, str, str]:
    return PARSER_NAME, parser_version(settings), settings.config_hash()
