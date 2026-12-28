"""Conservative deterministic high-risk query detector.

The system answers normal-risk text and procedural questions only. Any query that may ask for a
high-risk fact (fees, deadlines and dates, eligibility, office holders and contacts, portal
links) is classified HIGH and routed to abstention. The rules over-trigger on purpose:
a false HIGH costs an abstention, a false NORMAL can show an unverified high-risk value.
Recall is to be measured on the benchmark's risk labels, not assumed.

Two signals are combined: question patterns (what is being asked, e.g. "how long",
"last date") and the shared value detector (``core.values``) applied to the question itself
with recognised identifiers removed, so "Is 500 the fee?" or "submit by tomorrow?" are
HIGH while a course code or reference number alone is not.

The high-risk set itself is an open decision; the categories mirror its current
default and change only as a recorded design decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from core.identifiers import extract_identifiers
from core.temporal import qualifier_spans
from core.values import HIGH_RISK_KINDS, ValueKind, find_values

# v3: durations and shared value detection; v4: years that qualify an admission batch or a
# document edition ("2025 batch", "regulations 2019") are not date requests
DETECTOR_VERSION = "risk-rules-v4"


class Risk(StrEnum):
    HIGH = "high"
    NORMAL = "normal"


_RULES: dict[str, tuple[str, ...]] = {
    "fee": (
        r"\bfees?\b",
        r"\btuition\b",
        r"\bcharges?\b",
        r"\bcosts?\b",
        r"\bprice\b",
        r"\bamount\b",
        r"\bhow much\b",
        r"\bpay(?:ment|able|ing)?\b",
        r"\brefund",
        r"\bdeposit\b",
        r"\bstipend\b",
        r"\bfine\b",
        r"\bpenalty\b",
        r"₹|\brs\.?\s*\d|\binr\b|\brupees?\b",
        r"\bmess bill\b|\bhostel rent\b",
    ),
    "deadline_or_date": (
        r"\bdeadline",
        r"\blast date\b",
        r"\bdue\b",
        r"\bwhen\b",
        r"\bdates?\b",
        r"\bschedule\b",
        r"\btimetable\b|\btime table\b",
        r"\buntil\b|\btill\b",
        r"\bextended\b|\bextension of\b",
        r"\b(?:opens?|closes?|starts?|begins?|ends?|commences?)\b",
        r"\b(?:19|20)\d{2}\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
        # durations and processing times are time values too
        r"\bhow (?:long|soon|quickly|fast)\b",
        r"\bhow many (?:minutes|hours|days|weeks|months|semesters|years|working days)\b",
        r"\bduration\b|\btime (?:taken|required|limit|frame|period)\b|\btimeline\b",
        r"\bprocessing time\b|\bturn-?around\b|\bvalid(?:ity)? (?:for|period|till|until)\b",
    ),
    "eligibility": (
        r"\beligib",
        r"\bcriteria\b|\bcriterion\b",
        r"\bqualif",
        r"\bcut-?offs?\b",
        r"\branks?\b",
        r"\bminimum\b",
        r"\bpercentage\b|\bcgpa\b|\bgpa\b|\bmarks\b",
        r"\bcan i\b|\bam i\b|\bwill i\b|\bdo i (?:need|have)\b",
        r"\ballowed\b|\bentitled\b",
        r"\bquota\b|\breservation\b|\bage limit\b",
    ),
    "office_holder_or_contact": (
        r"\bwho (?:is|are|was)\b",
        r"\bcontact",
        r"\bphone\b|\btelephone\b|\bmobile\b|\bextension\b",
        r"\be-?mail\b",
        r"\baddress\b",
        r"\b(?:director|dean|registrar|hod|head of|warden|chairman|chairperson|coordinator)\b",
        r"\bin[- ]charge\b|\bofficer\b",
    ),
    "portal_or_link": (
        r"\blinks?\b",
        r"\burls?\b",
        r"\bwebsite\b|\bweb ?page\b|\bportal\b|\bsite\b",
        r"\blog ?in\b|\bsign ?in\b",
        r"\bdownload\b",
        r"\bapply online\b|\bonline (?:form|application|registration)\b",
        r"https?://|www\.",
    ),
}
_COMPILED = {k: tuple(re.compile(p, re.IGNORECASE) for p in v) for k, v in _RULES.items()}
_VALUE_CATEGORY = {
    ValueKind.CURRENCY: "fee",
    ValueKind.AMOUNT: "fee",
    ValueKind.DATE: "deadline_or_date",
    ValueKind.RELATIVE_DATE: "deadline_or_date",
    ValueKind.DURATION: "deadline_or_date",
    ValueKind.TIME_OF_DAY: "deadline_or_date",
    ValueKind.PERCENTAGE_OR_GRADE: "eligibility",
    ValueKind.ELIGIBILITY_CONDITION: "eligibility",
    ValueKind.EMAIL: "office_holder_or_contact",
    ValueKind.PHONE: "office_holder_or_contact",
    ValueKind.URL: "portal_or_link",
}
_DIGIT = re.compile(r"\d")
_CODE_TOKEN = re.compile(r"\b[A-Za-z]{2,6}[\s-]?\d{2,4}[A-Za-z]?\b")


def _without_identifiers(text: str) -> str:
    """Drop course-code-like tokens that the identifier extractor recognises, so their digits
    are not mistaken for a bare amount, date or rank (v2)."""
    known = set(extract_identifiers(text))
    return _CODE_TOKEN.sub(
        lambda m: " " if re.sub(r"[\s-]", "", m.group(0)).upper() in known else m.group(0), text
    )


@dataclass(frozen=True)
class RiskAssessment:
    risk: Risk
    categories: tuple[str, ...]  # high-risk categories that matched
    reasons: tuple[str, ...]  # matched rule patterns, for traces and recall analysis
    detector_version: str = DETECTOR_VERSION


def _mask_qualifier_years(text: str) -> str:
    """Blank the digits of years that only say which batch or document edition is meant, so
    the date and amount checks do not treat them as requested values. Everything else,
    including bare years, academic-year cycles and calendar words, is still checked."""
    chars = list(text)
    for start, end in qualifier_spans(text):
        for i in range(start, end):
            if chars[i].isdigit():
                chars[i] = " "
    return "".join(chars)


def assess(query: str) -> RiskAssessment:
    """Classify a (redacted) user query. Empty or unparseable input is HIGH (ambiguous)."""
    text = query.strip()
    if not text:
        return RiskAssessment(Risk.HIGH, ("ambiguous",), ("empty query",))
    text = _mask_qualifier_years(text)
    categories: list[str] = []
    reasons: list[str] = []
    for category, patterns in _COMPILED.items():
        hits = [p.pattern for p in patterns if p.search(text)]
        if hits:
            categories.append(category)
            reasons.extend(hits)
    for value in find_values(_without_identifiers(text), HIGH_RISK_KINDS):
        category = _VALUE_CATEGORY[value.kind]
        if category not in categories:
            categories.append(category)
        reasons.append(f"{value.kind.value}: {value.fragment}")
    if not categories and _DIGIT.search(_without_identifiers(text)):
        # A bare number (amount, date, rank) without other context: treat as ambiguous.
        categories.append("ambiguous")
        reasons.append("contains a number")
    risk = Risk.HIGH if categories else Risk.NORMAL
    return RiskAssessment(risk, tuple(categories), tuple(reasons))
