"""Deterministic extraction and matching of explicit institutional constraints.

Every constraint carries the verbatim span of the (redacted) question it came from, so
nothing is ever added that the user did not say. The same alias tables are used to check
whether evidence states a constraint (``core.planner.sufficiency``), so extraction and
checking agree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contracts.query import Constraint, Dimension
from core.temporal import explicit_time, matches, years_in

# Canonical value -> patterns that name it. Only forms that occur in NITT documents.
_PROGRAMMES: dict[str, str] = {
    "B.Tech": r"b\.?\s?tech\b|bachelor of technology",
    "B.Arch": r"b\.?\s?arch\b|bachelor of architecture",
    "B.Sc. B.Ed.": r"b\.?\s?sc\.?\s?b\.?\s?ed\b",
    "M.Tech": r"m\.?\s?tech\b|master of technology",
    "M.Arch": r"m\.?\s?arch\b",
    "M.Sc": r"m\.?\s?sc\b|master of science",
    "MBA": r"\bmba\b|master of business administration",
    "MCA": r"\bmca\b|master of computer applications",
    "MA": r"\bm\.a\.?(?=\s|$)|master of arts",
    "MS (by research)": (
        r"\bm\.?s\.?\s*\(?by research\)?|\bms\s+regulations?\b"
        r"|\bms\b(?=\s+(?:programme|program|scholars?|degree))"
    ),
    "Ph.D": r"\bph\.?\s?d\b|doctor(?:al|ate)|\bdoctor of philosophy",
    "UG": r"\bug\b|under-?graduate",
    "PG": r"\bpg\b|post-?graduate",
}
_DEPARTMENTS: dict[str, str] = {
    "Computer Science and Engineering": r"\bcse\b|computer science",
    "Electronics and Communication Engineering": r"\bece\b|electronics and communication",
    "Electrical and Electronics Engineering": r"\beee\b|electrical and electronics",
    "Mechanical Engineering": r"\bmech(?:anical)?\b",
    "Civil Engineering": r"\bcivil\b",
    "Chemical Engineering": r"\bchemical\b",
    "Production Engineering": r"\bproduction\b",
    "Metallurgical and Materials Engineering": r"\bmme\b|metallurg",
    "Instrumentation and Control Engineering": r"\bice\b|instrumentation",
    "Architecture": r"\barchitecture\b",
    "Physics": r"\bphysics\b",
    "Chemistry": r"\bchemistry\b",
    "Mathematics": r"\bmathematics\b|\bmaths\b",
    "Computer Applications": r"\bcomputer applications\b",
    "Management Studies": r"\bmanagement studies\b|\bdoms\b",
    "Humanities and Social Sciences": r"\bhumanities\b",
    "Energy and Environment": r"\benergy and environment\b|\bcee\b",
}
_CATEGORIES: dict[str, str] = {
    "SC/ST": r"\bsc\b(?:\s*/\s*st\b)?|\bst\b(?=\s+students?)|scheduled (?:caste|tribe)",
    "OBC": r"\bobc\b",
    "EWS": r"\bews\b",
    "PwD": r"\bpwd\b|\bpwbd\b|disabilit",
    "DASA": r"\bdasa\b",
    "ICCR": r"\biccr\b",
    "International": r"international students?|foreign nationals?",
    "Hosteller": r"\bhostellers?\b",
    "Day scholar": r"\bday scholars?\b",
}
_SEMESTER = re.compile(
    r"\b(?:odd|even|first|second|third|fourth|fifth|sixth|seventh|eighth)\s+semester\b"
    r"|\bsemester\s+(?:[ivx]{1,4}|[1-8])\b|\b[1-8](?:st|nd|rd|th)\s+semester\b"
    r"|\b(?:july|january)\s+session\b",
    re.IGNORECASE,
)
_TIME_DIMENSION = {
    "academic_year": Dimension.ACADEMIC_YEAR,
    "admission_batch": Dimension.ADMISSION_BATCH,
    "publication_year": Dimension.PUBLICATION_YEAR,
    "document_edition": Dimension.DOCUMENT_EDITION,
}
_COMPILED: dict[Dimension, dict[str, re.Pattern[str]]] = {
    Dimension.PROGRAMME: {k: re.compile(v, re.IGNORECASE) for k, v in _PROGRAMMES.items()},
    Dimension.DEPARTMENT: {k: re.compile(v, re.IGNORECASE) for k, v in _DEPARTMENTS.items()},
    Dimension.STUDENT_CATEGORY: {k: re.compile(v, re.IGNORECASE) for k, v in _CATEGORIES.items()},
}


def extract_constraints(question: str) -> tuple[Constraint, ...]:
    """Explicit constraints stated in ``question``, in order of appearance."""
    found: list[tuple[int, Constraint]] = []
    for dimension, table in _COMPILED.items():
        for value, pattern in table.items():
            m = pattern.search(question)
            if m:
                found.append(
                    (m.start(), Constraint(dimension=dimension, value=value, quote=m.group(0)))
                )
    for m in _SEMESTER.finditer(question):
        found.append(
            (
                m.start(),
                Constraint(
                    dimension=Dimension.SEMESTER, value=m.group(0).lower(), quote=m.group(0)
                ),
            )
        )
    for t in explicit_time(question):
        if t.kind in _TIME_DIMENSION:
            found.append(
                (
                    t.start,
                    Constraint(dimension=_TIME_DIMENSION[t.kind], value=t.value, quote=t.quote),
                )
            )
    found.sort(key=lambda f: f[0])
    unique: dict[tuple[Dimension, str], Constraint] = {}
    for _, c in found:
        unique.setdefault((c.dimension, c.value), c)
    return tuple(unique.values())


def normalise(dimension: Dimension, quote: str) -> str | None:
    """The canonical value for a quoted constraint, or None when the quote names nothing
    this dimension recognises (the constraint is then dropped, never guessed)."""
    if dimension in _COMPILED:
        for value, pattern in _COMPILED[dimension].items():
            if pattern.search(quote):
                return value
        return None
    if dimension is Dimension.SEMESTER:
        m = _SEMESTER.search(quote)
        return m.group(0).lower() if m else None
    if dimension in (
        Dimension.ACADEMIC_YEAR,
        Dimension.ADMISSION_BATCH,
        Dimension.PUBLICATION_YEAR,
        Dimension.DOCUMENT_EDITION,
    ):
        years = years_in(quote)
        return years[0] if years else None
    if dimension is Dimension.OFFICE:
        text = " ".join(quote.split())
        return text if 3 <= len(text) <= 80 else None
    return None


@dataclass(frozen=True)
class ConstraintCheck:
    constraint: Constraint
    stated: bool  # the evidence names the constraint's value


def evidence_states(constraint: Constraint, title: str, url: str, header: str, text: str) -> bool:
    """Whether a piece of evidence names the constraint's value. Year constraints compare
    year mentions in the title, URL and heading path, plus the passage text."""
    haystack = f"{title} {url} {header} {text}"
    dim = constraint.dimension
    if dim in _COMPILED:
        pattern = _COMPILED[dim].get(constraint.value)
        return bool(pattern and pattern.search(haystack))
    if dim in (
        Dimension.ACADEMIC_YEAR,
        Dimension.ADMISSION_BATCH,
        Dimension.PUBLICATION_YEAR,
        Dimension.DOCUMENT_EDITION,
    ):
        return matches(constraint.value, years_in(haystack))
    words = [w for w in re.findall(r"[a-z0-9]+", constraint.value.lower()) if len(w) > 2]
    low = haystack.lower()
    return bool(words) and all(w in low for w in words)


def scoped_to(constraint: Constraint, label: str) -> bool:
    """Whether an evidence group's label (a span of the question) states the constraint."""
    return evidence_states(constraint, "", "", "", label)
