"""Deterministic query understanding for the fast paths and routing (I11, I14).

Runs before any model call and needs none:

* redaction of personal identifiers (I14) - everything downstream sees the redacted text;
* the conservative high-risk detector (``core.risk``);
* exact identifiers (course codes, reference numbers) for the identifier channel;
* explicit years and academic cycles (``core.temporal``);
* navigational intent ("link to", "website of", "where can I download ...").

The schema-constrained LLM query contract is not called in this version; its
place in the lifecycle is after these fast checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.identifiers import extract_identifiers
from core.redact import redact
from core.risk import RiskAssessment, assess
from core.temporal import years_in

_NAVIGATIONAL = re.compile(
    r"\b(?:links?|urls?|website|web ?page|web ?site|home ?page|portal)\b"
    r"|^\s*(?:where|how)\s+(?:can|do|should)\s+i\s+(?:find|download|get|access|see|open)\b"
    r"|\b(?:download|open)\b.*\b(?:form|page|document|brochure|handbook|calendar|syllabus)\b"
    r"|\bpage (?:for|of|about)\b"
    r"|\bwhere\b.*\bpages?\b",
    re.IGNORECASE,
)
_NAV_WORDS = re.compile(
    r"\b(?:links?|urls?|website|web ?page|web ?site|home ?page|portal|page|official|nitt|nit|"
    r"trichy|tiruchirappalli|where|how|can|do|should|i|find|download|get|access|see|open|"
    r"give|me|show|please|the|a|an|of|for|to|about|is|what|which)\b",
    re.IGNORECASE,
)
_MARKERS = re.compile(r"\[(?:EMAIL|PHONE|ROLL_NO)\]")
_PROCEDURAL = re.compile(
    r"\bhow (?:do|can|should|to)\b|\bprocedure\b|\bprocess\b|\bsteps?\b|\bapply\b", re.I
)


@dataclass(frozen=True)
class Understanding:
    question: str  # redacted
    search_query: str  # redacted, with the redaction markers removed
    redactions: dict[str, int]
    risk: RiskAssessment
    navigational: bool
    link_purpose: str
    procedural: bool
    identifiers: tuple[str, ...]
    explicit_years: tuple[str, ...]


def understand(raw_question: str) -> Understanding:
    red = redact(raw_question.strip())
    q = red.text
    navigational = bool(_NAVIGATIONAL.search(q))
    purpose = " ".join(_NAV_WORDS.sub(" ", q).split()) if navigational else ""
    search_query = " ".join(_MARKERS.sub(" ", q).split())
    return Understanding(
        question=q,
        search_query=search_query,
        redactions={k: v for k, v in red.counts.items() if v},
        risk=assess(search_query),
        navigational=navigational,
        link_purpose=purpose.strip(" ?.!"),
        procedural=bool(_PROCEDURAL.search(q)),
        identifiers=tuple(extract_identifiers(search_query)),
        explicit_years=years_in(q),
    )
