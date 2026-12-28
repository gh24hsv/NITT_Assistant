"""Exact identifiers for the identifier retrieval channel.

The same function extracts identifiers from chunk text at ingest and from the query at
search time, so matching is exact on a normalised form (upper case, no spaces or dots):
course codes (``CSPC31``, ``MA 101``), reference numbers (``NITT/Estt/Unit-II/2025-26/110``),
degree abbreviations (``B.Tech`` -> ``BTECH``) and upper-case abbreviations (``JoSAA``,
``DASA``, ``UG``). Common upper-case English words are excluded, because headings in the
corpus are often written in capitals.
"""

from __future__ import annotations

import re

IDENTIFIER_VERSION = "ids-v1"

_COURSE = re.compile(r"\b([A-Z]{2,5})\s?(\d{2,4}[A-Z]?)\b")
_REFERENCE = re.compile(r"\b(?:NITT?|NIT)\s?/[A-Za-z0-9.&()\-]+(?:/[A-Za-z0-9.&()\-]+)+")
_DEGREE = re.compile(
    r"\b(B|M)\.?\s?(Tech|Arch|Sc|Com|Ed|Des|Phil|Plan|E|A|S)\b\.?|\bPh\.?\s?D\b\.?|\bMBA\b|\bMCA\b",
    re.IGNORECASE,
)
# Runs of three or more capitalised words (headings written in capitals); inside them only
# short tokens (<= 4 letters) count as abbreviations.
_CAPS_RUN = re.compile(r"(?:\b[A-Z]{2,}\b[\s,/&()\-]*){3,}")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
# Mixed or upper case abbreviations: at least two capitals, letters only, 2-8 characters.
_ABBREVIATION = re.compile(r"\b(?=[A-Za-z]*[A-Z][A-Za-z]*[A-Z])[A-Za-z]{2,8}\b")
_COMMON_CAPS = frozenset(
    [
        "THE",
        "AND",
        "FOR",
        "WITH",
        "FROM",
        "THAT",
        "THIS",
        "ARE",
        "NOT",
        "ALL",
        "ANY",
        "BUT",
        "HAS",
        "HAVE",
        "WAS",
        "WERE",
        "WILL",
        "SHALL",
        "MAY",
        "CAN",
        "ITS",
        "OUR",
        "YOU",
        "YOUR",
        "OF",
        "IN",
        "ON",
        "AT",
        "TO",
        "BY",
        "OR",
        "AN",
        "AS",
        "IS",
        "IT",
        "BE",
        "NO",
        "SO",
        "IF",
        "ON",
        "UP",
        "DO",
        "GO",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "IX",
        "XI",
        "XII",
        "NATIONAL",
        "INSTITUTE",
        "TECHNOLOGY",
        "TIRUCHIRAPPALLI",
        "TIRUCHIRAPALLI",
        "TRICHY",
        "TAMIL",
        "NADU",
        "INDIA",
        "OFFICE",
        "SECTION",
        "CIRCULAR",
        "NOTICE",
        "DATE",
        "SUB",
        "REF",
        "REG",
        "FEE",
        "FEES",
        "TOTAL",
        "AMOUNT",
        "YEAR",
        "SEMESTER",
        "STUDENTS",
        "STUDENT",
        "HOSTEL",
        "ACADEMIC",
        "ADMISSION",
        "ADMISSIONS",
        "DETAILS",
        "NAME",
        "NOTE",
        "PAGE",
        "ODD",
        "EVEN",
        "FIRST",
        "SECOND",
        "THIRD",
        "FOURTH",
        "FINAL",
        "ONLY",
        "ALSO",
        "PER",
        "NEW",
        "OLD",
        "RULES",
        "RULE",
        "REGULATIONS",
        "DEPARTMENT",
        "DEAN",
        "DIRECTOR",
        "REGISTRAR",
        "PROFESSOR",
        "HEAD",
        "CHAIRMAN",
        "MEMBER",
        "SECRETARY",
    ]
)


def _norm(text: str) -> str:
    return re.sub(r"[\s.]", "", text).upper()


def extract_identifiers(text: str) -> list[str]:
    """Sorted, de-duplicated normalised identifiers found in ``text``."""
    found: set[str] = set()
    for m in _REFERENCE.finditer(text):
        found.add(_norm(m.group(0)).rstrip("/"))
    for m in _COURSE.finditer(text):
        if m.group(1) not in _COMMON_CAPS and not _YEAR.match(m.group(2)):
            found.add(_norm(m.group(1) + m.group(2)))
    for m in _DEGREE.finditer(text):
        found.add(_norm(m.group(0)))
    runs = [m.span() for m in _CAPS_RUN.finditer(text)]
    for m in _ABBREVIATION.finditer(text):
        token = m.group(0)
        in_run = any(a <= m.start() < b for a, b in runs)
        if token.upper() not in _COMMON_CAPS and not (in_run and len(token) > 4):
            found.add(token.upper())
    return sorted(found)
