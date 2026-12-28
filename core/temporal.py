"""Explicit time references in questions and year mentions in documents (first, limited
version).

Only explicit references are recognised: calendar years (``2025``) and academic or admission
cycles (``2024-25``, ``2024-2025``, ``2024/25``). They become a *soft preference*: evidence
whose title, URL or header names the same year is ordered first. Nothing is excluded and no
validity is inferred, because applicability metadata (effective dates, supersession) is not
extracted yet (unknown metadata never excludes). Relative references ("this
year", "next semester") are not resolved here; they need the academic-calendar facts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CYCLE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[-\u2013/]\s*((?:19|20)?\d{2})(?!\d)")
_YEAR = re.compile(r"(?<![\d-])((?:19|20)\d{2})(?![\d])")


def _cycle(start: str, end: str) -> str | None:
    tail = end[-2:]
    if int(tail) != (int(start) + 1) % 100:
        return None
    return f"{start}-{tail}"


def years_in(text: str) -> tuple[str, ...]:
    """Normalised year references in order of first appearance: ``2024-25`` or ``2025``."""
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _CYCLE.finditer(text):
        norm = _cycle(m.group(1), m.group(2))
        if norm:
            found.append(norm)
            spans.append(m.span())
    for m in _YEAR.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        found.append(m.group(1))
    return tuple(dict.fromkeys(found))


def matches(constraint: str, mentioned: tuple[str, ...]) -> bool:
    """A document year mention satisfies an explicit constraint.

    ``2024-25`` matches ``2024-25``; a bare ``2025`` matches ``2025`` and any cycle that
    starts or ends in it (``2024-25``, ``2025-26``).
    """
    if constraint in mentioned:
        return True
    if "-" in constraint:
        return False
    for m in mentioned:
        if "-" in m:
            start = m[:4]
            end = str(int(start) + 1)
            if constraint in (start, end):
                return True
    return False


# --- explicit time constraints in questions --------------------------------------------
#
# A year in a question can mean different things, and they are not interchangeable:
#
# * academic year ("2025-26", "academic year 2025"): the year a rule or fee is for;
# * admission batch ("2025 batch", "admitted in 2024"): which cohort's rules apply;
# * publication year ("circular issued in 2023"): when a document was issued;
# * document edition ("B.Tech regulations 2019", "2019 onwards"): which version of a
#   document series.
#
# None of them is the fetch date (``first_observed_at``) or an effective date, which is
# unknown until metadata extraction states it. Only these explicit forms are recognised.

_YR = r"((?:19|20)\d{2})(?:\s*[-\u2013/]\s*((?:19|20)?\d{2}))?"
_SERIES = r"(?:regulations?|rules|curricul(?:um|a)|syllabus|scheme|handbook)"
_TIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "admission_batch",
        re.compile(
            rf"\b{_YR}\s+(?:batch(?:es)?|admitted|admissions?|entry)\b"
            rf"|\b(?:batch|admitted|admission|joined|entry)\s+(?:of\s+|in\s+|year\s+)?{_YR}",
            re.IGNORECASE,
        ),
    ),
    (
        "document_edition",
        re.compile(
            rf"\b{_SERIES}\s+(?:of\s+|from\s+)?{_YR}(?:\s+onwards)?"
            rf"|\b{_YR}\s+(?:{_SERIES}|onwards)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "publication_year",
        re.compile(
            rf"\b(?:published|issued|dated|released)\s+(?:in\s+|on\s+)?{_YR}",
            re.IGNORECASE,
        ),
    ),
    (
        "academic_year",
        re.compile(rf"\b(?:academic\s+year|AY)\s+{_YR}|(?<!\d){_YR}(?=\D|$)", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class TimeMention:
    kind: str  # admission_batch, document_edition, publication_year, academic_year, year
    value: str  # normalised: "2025" or "2025-26"
    quote: str
    start: int
    end: int


def _normalise(start: str, end: str | None) -> str | None:
    if end is None:
        return start
    return _cycle(start, end)


def explicit_time(text: str) -> tuple[TimeMention, ...]:
    """Explicit time references in a question, each with its kind. A bare calendar year
    with no context is kind ``year``; a bare cycle (``2025-26``) is an academic year."""
    found: list[TimeMention] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in _TIME_PATTERNS:
        for m in pattern.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            groups = [g for g in m.groups()]
            start, end = next(
                ((groups[i], groups[i + 1]) for i in range(0, len(groups), 2) if groups[i]),
                (None, None),
            )
            if start is None:
                continue
            value = _normalise(start, end)
            if value is None:
                continue
            resolved = kind
            if (
                kind == "academic_year"
                and end is None
                and not re.match(r"(?i)(?:academic\s+year|AY)\b", m.group(0))
            ):
                resolved = "year"
            found.append(TimeMention(resolved, value, m.group(0).strip(), *m.span()))
            taken.append(m.span())
    ordered = sorted(found, key=lambda t: t.start)
    # "regulations 2014 and 2019", "the 2024 and 2025 batches": a bare year coordinated
    # with a qualified one shares its kind
    for _ in range(2):
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            if not _COORDINATED.match(text[a.end : b.start]):
                continue
            if a.kind == "year" and b.kind != "year":
                ordered[i] = TimeMention(b.kind, a.value, a.quote, a.start, a.end)
            elif b.kind == "year" and a.kind != "year":
                ordered[i + 1] = TimeMention(a.kind, b.value, b.quote, b.start, b.end)
    return tuple(ordered)


_COORDINATED = re.compile(r"^\s*(?:,|and|or|vs\.?|versus|with|to|&)\s*$", re.IGNORECASE)


def qualifier_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Spans of years that qualify *which* rules or documents are meant (admission batch,
    document edition) rather than ask for a date. ``core.risk`` ignores these spans."""
    return tuple(
        (t.start, t.end)
        for t in explicit_time(text)
        if t.kind in ("admission_batch", "document_edition")
    )
