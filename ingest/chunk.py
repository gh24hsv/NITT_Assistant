"""Structure-aware chunking with deterministic headers.

* A chunk never crosses a heading: each chunk belongs to one heading path, and its
  ``header_det`` is ``document title > heading > sub-heading`` built from the blocks' parent
  chain (no LLM; ``header_llm`` stays empty).
* Dependency units (step lists, condition/exception pairs, table + footnotes, table +
  adjacent caption) are packed whole. Only a unit larger than the hard limit is divided:
  tables by rows with the header rows repeated and footnotes attached to every part; other
  units at block boundaries. Each such division is counted and reported.
* ``identifiers`` holds the exact identifiers of header and body (``core.identifiers``).
* v3 also bounds every chunk by tokens as embedded (``max_tokens``, counted with the
  embedding model's tokenizer). A table larger than the bound becomes token-bounded
  fragments: header rows, captions and footnotes are repeated in every fragment, rows are
  never cut, and when one row is too wide the table is split by columns with the leading
  identifying columns repeated, so no value is separated from its row label or column
  header. Each fragment's header names its rows and columns (``rows 26-50 of 120``); the
  complete table stays one immutable block that every fragment links to.

Chunks for one parse revision and one chunking config are written in a single transaction.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from config.ingest import ChunkSettings
from core.identifiers import IDENTIFIER_VERSION, extract_identifiers

HEADING_TYPES = frozenset({"title", "heading"})
_SEP = " > "

TokenCounter = Callable[[str, str], int]  # (header, body) -> tokens as the embedder sees them


@dataclass(frozen=True)
class BlockRow:
    block_id: int
    ord: int
    type: str
    text: str
    parent_block_id: int | None
    page: int | None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkDraft:
    header: str
    body: str
    block_ids: tuple[int, ...]
    identifiers: tuple[str, ...]


@dataclass
class ChunkStats:
    chunks: int = 0
    split_tables: int = 0
    split_units: int = 0
    table_fragments: int = 0  # v3: fragments produced from token-bounded tables
    column_split_tables: int = 0  # v3: tables that also needed a column split
    over_token_limit: int = 0  # v3: chunks still above max_tokens (one indivisible row/block)
    words: list[int] = field(default_factory=list)


def _words(text: str) -> int:
    return len(text.split())


def _render(block: BlockRow) -> str:
    marker = block.attrs.get("marker")
    if block.type == "list_item" and marker and not block.text.startswith(str(marker)):
        return f"{marker} {block.text}"
    return block.text


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _heading_path(block: BlockRow, by_id: dict[int, BlockRow]) -> list[str]:
    path: list[str] = []
    parent = block.parent_block_id
    while parent is not None:
        head = by_id[parent]
        path.append(" ".join(head.text.split())[:120])
        parent = head.parent_block_id
    return list(reversed(path))


def _header(title: str, path: list[str]) -> str:
    title = " ".join(title.split())
    parts = [title[:160]] if title else []
    for p in path:
        if not parts or p.casefold() != parts[-1].casefold():
            parts.append(p)
    return _SEP.join(parts)


def _split_table(table: BlockRow, extras: list[BlockRow], rows_per_part: int) -> list[str]:
    """Split a markdown table by rows, repeating the header rows in every part."""
    lines = table.text.splitlines()
    sep = next(
        (
            i
            for i, ln in enumerate(lines)
            if set(ln.replace("|", "").strip()) <= {"-", ":"} and "-" in ln
        ),
        None,
    )
    head, rows = (lines[: sep + 1], lines[sep + 1 :]) if sep is not None else ([], lines)
    tail = "\n".join(_render(b) for b in extras)
    parts = []
    for i in range(0, max(1, len(rows)), rows_per_part):
        body = "\n".join(head + rows[i : i + rows_per_part])
        parts.append(f"{body}\n{tail}".strip())
    return parts


# -- v3: token-bounded table fragments --------------------------------------------------


def _is_separator(line: str) -> bool:
    return "-" in line and set(line.replace("|", "").strip()) <= {"-", ":"}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _parse_table(text: str) -> tuple[list[list[str]], list[list[str]]] | None:
    """Markdown table -> (header rows, body rows) of trimmed cells; None if not a pipe table."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or not all(ln.lstrip().startswith("|") for ln in lines):
        return None
    sep = next((i for i, ln in enumerate(lines) if _is_separator(ln)), None)
    head_lines, body_lines = (lines[:sep], lines[sep + 1 :]) if sep is not None else ([], lines)
    head, body = [_cells(ln) for ln in head_lines], [_cells(ln) for ln in body_lines]
    width = max(len(r) for r in head + body)
    return [r + [""] * (width - len(r)) for r in head], [r + [""] * (width - len(r)) for r in body]


def _ranges(indexes: list[int]) -> str:
    """0-based column indexes -> '1, 3-5' (1-based)."""
    out: list[str] = []
    for i in indexes:
        if out and out[-1].split("-")[-1] == str(i):
            out[-1] = f"{out[-1].split('-')[0]}-{i + 1}"
        else:
            out.append(str(i + 1))
    return ", ".join(out)


def _fragment_table(
    table: BlockRow,
    extras: list[BlockRow],
    header: str,
    settings: ChunkSettings,
    count: TokenCounter,
    stats: ChunkStats,
) -> list[tuple[str, str]]:
    """Token-bounded fragments of one table as (header suffix, body)."""
    assert settings.max_tokens is not None
    limit = settings.max_tokens
    before = "\n".join(_render(b) for b in extras if b.type == "caption")
    after = "\n".join(_render(b) for b in extras if b.type != "caption")
    parsed = _parse_table(table.text)
    if parsed is None:  # not a pipe table: fall back to whole lines
        head: list[list[str]] = []
        rows = [[ln] for ln in table.text.splitlines() if ln.strip()]
        width, plain = 1, True
    else:
        head, rows = parsed
        width, plain = max(1, len(head[0]) if head else len(rows[0]) if rows else 1), False
    n = len(rows)
    worst = f" (table rows {n}-{n} of {n}, columns 1, {width}-{width} of {width})"

    def render(cols: list[int], rws: list[list[str]]) -> str:
        if plain:
            lines = [r[0] for r in rws]
        else:
            lines = ["| " + " | ".join(r[c] for c in cols) + " |" for r in head]
            if head:
                lines.append("|" + "---|" * len(cols))
            lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rws]
        return "\n".join(x for x in (before, "\n".join(lines), after) if x)

    def fits(cols: list[int], rws: list[list[str]]) -> bool:
        return count(header + worst, render(cols, rws)) <= limit

    every = list(range(width))
    if fits(every, rows):
        return [("", render(every, rows))]
    groups = [every]
    if not plain and not all(fits(every, [r]) for r in rows):
        ident = every[: min(settings.table_id_columns or 0, width - 1)]
        groups, group = [], list[int]()
        for c in every[len(ident) :]:
            if group and not all(fits(ident + group + [c], [r]) for r in rows):
                groups.append(ident + group)
                group = []
            group.append(c)
        if group:
            groups.append(ident + group)
        stats.column_split_tables += 1
    out: list[tuple[str, str]] = []
    for cols in groups:
        i = 0
        while i < max(n, 1):
            j = i + 1
            while j < n and fits(cols, rows[i : j + 1]):
                j += 1
            where = f"rows {i + 1}-{min(j, n)} of {n}"
            if len(groups) > 1:
                where += f", columns {_ranges(cols)} of {width}"
            out.append((f" (table {where})", render(cols, rows[i:j])))
            i = j
    stats.table_fragments += len(out)
    return out


def build_chunks(
    blocks: list[BlockRow],
    dependencies: list[tuple[int, int]],
    title: str,
    settings: ChunkSettings,
    stats: ChunkStats | None = None,
    count_tokens: TokenCounter | None = None,
) -> list[ChunkDraft]:
    """Pure chunking over one parse revision's blocks (ordered by ``ord``).

    With ``settings.max_tokens`` set (v3), ``count_tokens`` must count the embedder's input
    tokens for a (header, body) pair."""
    stats = stats if stats is not None else ChunkStats()
    if settings.max_tokens is not None and count_tokens is None:
        raise ValueError("a token-bounded chunking config needs a token counter")
    limit = settings.max_tokens

    def over(header: str, body: str) -> bool:
        return limit is not None and count_tokens is not None and count_tokens(header, body) > limit

    by_id = {b.block_id: b for b in blocks}
    content = [
        b for b in blocks if b.type not in HEADING_TYPES and b.type not in settings.skip_types
    ]
    uf = _UnionFind()
    for b in content:
        uf.find(b.block_id)
    content_ids = {b.block_id for b in content}
    for dependent, target in dependencies:
        if dependent in content_ids and target in content_ids:
            uf.union(dependent, target)
    for prev, cur in itertools.pairwise(content):  # captions travel with tables
        if {prev.type, cur.type} == {
            "caption",
            "table",
        } and prev.parent_block_id == cur.parent_block_id:
            uf.union(prev.block_id, cur.block_id)

    # Units in document order, each placed at its first block; grouped by heading parent.
    units: dict[int, list[BlockRow]] = {}
    for b in content:
        units.setdefault(uf.find(b.block_id), []).append(b)
    ordered = sorted(units.values(), key=lambda u: u[0].ord)

    drafts: list[ChunkDraft] = []

    def emit(header: str, members: list[BlockRow], body: str) -> None:
        heading_ids = _heading_ids(members[0], by_id) if members else []
        ids = tuple(dict.fromkeys([*heading_ids, *(m.block_id for m in members)]))
        drafts.append(
            ChunkDraft(header, body, ids, tuple(extract_identifiers(f"{header}\n{body}")))
        )
        stats.words.append(_words(body))
        stats.over_token_limit += over(header, body)

    current: list[BlockRow] = []
    current_parent: int | None = None
    current_header = ""

    def text_of(members: list[BlockRow]) -> str:
        return "\n".join(_render(b) for b in members)

    def flush() -> None:
        nonlocal current
        if current:
            emit(current_header, current, "\n".join(_render(b) for b in current))
        current = []

    for unit in ordered:
        parent = unit[0].parent_block_id
        header = _header(title, _heading_path(unit[0], by_id))
        size = sum(_words(b.text) for b in unit)
        if parent != current_parent or (
            current
            and (
                sum(_words(b.text) for b in current) + size > settings.max_words
                or over(header, text_of(current + unit))
            )
        ):
            flush()
        current_parent, current_header = parent, header
        if size > settings.max_words or over(header, text_of(unit)):
            flush()
            tables = [b for b in unit if b.type == "table"]
            if len(tables) == 1 and limit is not None and count_tokens is not None:
                extras = [b for b in unit if b.type != "table"]
                fragments = _fragment_table(
                    tables[0], extras, header, settings, count_tokens, stats
                )
                stats.split_tables += len(fragments) > 1
                for suffix, part in fragments:
                    emit(header + suffix, unit, part)
            elif len(tables) == 1:
                extras = [b for b in unit if b.type != "table"]
                parts = _split_table(tables[0], extras, settings.table_rows_per_part)
                stats.split_tables += len(parts) > 1
                for i, part in enumerate(parts, 1):
                    suffix = f" (table part {i}/{len(parts)})" if len(parts) > 1 else ""
                    emit(header + suffix, unit, part)
            else:
                stats.split_units += 1
                piece: list[BlockRow] = []
                for b in unit:
                    if piece and (
                        sum(_words(x.text) for x in piece) + _words(b.text) > settings.max_words
                        or over(header, text_of([*piece, b]))
                    ):
                        emit(header, piece, "\n".join(_render(x) for x in piece))
                        piece = []
                    piece.append(b)
                if piece:
                    emit(header, piece, "\n".join(_render(x) for x in piece))
            continue
        current.extend(unit)
        if sum(_words(b.text) for b in current) >= settings.target_words:
            flush()
    flush()

    if not drafts:  # a page with headings only: index the headings rather than nothing
        heads = [b for b in blocks if b.type in HEADING_TYPES]
        if heads:
            body = "\n".join(b.text for b in heads)
            drafts.append(
                ChunkDraft(
                    title.strip(),
                    body,
                    tuple(b.block_id for b in heads),
                    tuple(extract_identifiers(body)),
                )
            )
            stats.words.append(_words(body))
    stats.chunks = len(drafts)
    return drafts


def _heading_ids(first: BlockRow, by_id: dict[int, BlockRow]) -> list[int]:
    """The heading chain of a chunk's first block, linked for provenance (once per chunk)."""
    ids: list[int] = []
    parent = first.parent_block_id
    while parent is not None:
        ids.append(parent)
        parent = by_id[parent].parent_block_id
    return list(reversed(ids))


# -- database stage ---------------------------------------------------------------------


def ensure_chunking_config(conn: psycopg.Connection[Any], settings: ChunkSettings) -> int:
    params = {**settings.params(), "identifiers": IDENTIFIER_VERSION}
    conn.execute(
        "INSERT INTO chunking_config (chunker_version, params) VALUES (%s, %s)"
        " ON CONFLICT (chunker_version, params) DO NOTHING",
        (settings.chunker_version, Jsonb(params)),
    )
    row = conn.execute(
        "SELECT chunking_config_id FROM chunking_config WHERE chunker_version = %s AND params = %s",
        (settings.chunker_version, Jsonb(params)),
    ).fetchone()
    assert row is not None
    return int(row[0])


def load_blocks(
    conn: psycopg.Connection[Any], parse_revision_id: int
) -> tuple[list[BlockRow], list[tuple[int, int]]]:
    rows = conn.execute(
        "SELECT block_id, ord, type, text, parent_block_id, page, attrs FROM block"
        " WHERE parse_revision_id = %s ORDER BY ord",
        (parse_revision_id,),
    ).fetchall()
    deps = conn.execute(
        "SELECT block_id, depends_on_block_id FROM block_dependency WHERE parse_revision_id = %s",
        (parse_revision_id,),
    ).fetchall()
    return (
        [BlockRow(r[0], r[1], r[2], r[3], r[4], r[5], r[6] or {}) for r in rows],
        [(int(a), int(b)) for a, b in deps],
    )


def insert_chunks(
    conn: psycopg.Connection[Any],
    parse_revision_id: int,
    chunking_config_id: int,
    drafts: list[ChunkDraft],
) -> list[int]:
    """Insert all chunks of one revision; call inside a transaction."""
    ids = []
    with conn.cursor() as cur:
        for ord_, d in enumerate(drafts):
            cur.execute(
                "INSERT INTO chunk (parse_revision_id, chunking_config_id, ord, header_det, body,"
                " identifiers) VALUES (%s, %s, %s, %s, %s, %s) RETURNING chunk_id",
                (
                    parse_revision_id,
                    chunking_config_id,
                    ord_,
                    d.header,
                    d.body,
                    list(d.identifiers),
                ),
            )
            row = cur.fetchone()
            assert row is not None
            chunk_id = int(row[0])
            ids.append(chunk_id)
            for i, block_id in enumerate(d.block_ids):
                cur.execute(
                    "INSERT INTO chunk_block (chunk_id, block_id, parse_revision_id, ord)"
                    " VALUES (%s, %s, %s, %s)",
                    (chunk_id, block_id, parse_revision_id, i),
                )
    return ids
