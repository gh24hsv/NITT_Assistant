"""Extractive evidence selection (I8-I10).

Picks verbatim sentences or list lines from retrieved evidence that cover the question's
content terms. Nothing is paraphrased, so the text shown is exactly the source text, and
each excerpt carries the evidence id it came from. Sentences containing a high-risk value
(``core.values``: amounts, dates, relative dates, durations, eligibility thresholds,
contacts, links) are withheld and counted, because no structured fact verifies them yet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contracts.evidence import EvidenceItem
from core.labels import source_label
from core.verify import content_terms, high_risk_values

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])|\n+")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")
# numbered, lettered or bulleted lines; PDFs often use a middle dot or other bullet glyphs
_BULLETS = "-*\u2022\u00b7\u25aa\u25e6\u25cf\u2023\u2043"
_LIST_ITEM = re.compile(rf"^\s*(?:\d{{1,2}}[.)]|[a-z][.)]|[{_BULLETS}])\s+")


@dataclass(frozen=True)
class Excerpt:
    evidence_id: str
    text: str
    score: float  # fraction of question terms covered


@dataclass(frozen=True)
class Extraction:
    excerpts: tuple[Excerpt, ...]
    withheld: int  # relevant sentences withheld for containing high-risk values
    best_overlap: float


def _units(text: str) -> list[str]:
    out = []
    for raw in _SPLIT.split(text):
        unit = " ".join(raw.split())
        if len(unit) < 25 or _TABLE_RULE.match(unit):
            continue
        out.append(unit.replace("|", " ").strip() if unit.startswith("|") else unit)
    return out


def _clip(unit: str, max_chars: int) -> str:
    if len(unit) <= max_chars:
        return unit
    cut = unit[:max_chars].rsplit(" ", 1)[0]
    return f"{cut} …"


def extract(
    question: str,
    items: list[EvidenceItem],
    *,
    min_overlap: float,
    max_excerpts: int,
    max_chars: int,
    procedural: bool = False,
    in_context: bool = False,
) -> Extraction:
    """``in_context``: terms found in the passage's document label and heading path count as
    covered. Used for an evidence group whose words name a document or section ("B.Tech
    regulations 2014", "hostel procedure") rather than words of a sentence."""
    wanted = content_terms(question)
    if not wanted:
        return Extraction((), 0, 0.0)
    scored: list[tuple[float, int, int, str, str]] = []  # (score, item rank, position, id, text)
    withheld = 0
    best = 0.0
    for rank, item in enumerate(items):
        units = _units(item.text)
        context = ""
        if in_context:
            c = item.citation
            context = f"{source_label(c.title, c.canonical_url)} {item.header} "
        for pos, unit in enumerate(units):
            overlap = len(wanted & content_terms(f"{context}{unit}")) / len(wanted)
            # a step of a procedure is relevant when its list is: score list items by the
            # overlap of the chunk's heading path plus the line
            if procedural and _LIST_ITEM.match(unit):
                overlap = max(
                    overlap, len(wanted & content_terms(f"{item.header} {unit}")) / len(wanted)
                )
            if overlap < min_overlap:
                continue
            if high_risk_values(unit):
                withheld += 1
                continue
            best = max(best, overlap)
            scored.append((overlap, rank, pos, item.evidence_id, _clip(unit, max_chars)))
    # best units first; ties prefer better-ranked evidence, then document order
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    seen: set[str] = set()
    unique = []
    for s in scored:
        key = s[4].lower()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    chosen = unique[:max_excerpts]
    if procedural and chosen and any(_LIST_ITEM.match(s[4]) for s in chosen):
        # a procedure is shown whole: every step of the best passage, in order (bounded)
        rank = chosen[0][1]
        item = items[rank]
        units = _units(item.text)
        steps = [
            (chosen[0][0], rank, pos, item.evidence_id, _clip(unit, max_chars))
            for pos, unit in enumerate(units)
            if not high_risk_values(unit)
        ]
        withheld = len(units) - len(steps)
        chosen = steps[: max_excerpts * 3]
    chosen.sort(key=lambda s: (s[1], s[2]))  # present in evidence order
    return Extraction(
        tuple(Excerpt(eid, text, round(score, 3)) for score, _, _, eid, text in chosen),
        withheld,
        round(best, 3),
    )
