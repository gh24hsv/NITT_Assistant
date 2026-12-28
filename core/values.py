"""Shared detection of exact values in text (I8, I9, I14).

One typed detector serves every path that must not state an unverified value:

* generated prose (``core.verify.lint_prose``) may contain **no** value of any kind, since
  exact values may only come from server-filled placeholders;
* verbatim excerpts (``core.extract``) withhold sentences that contain a **high-risk** value
  (fees and amounts, dates and deadlines, durations, eligibility conditions, contacts and
  links), because no structured fact verifies them yet;
* the query risk detector (``core.risk``) routes a question that itself contains a
  high-risk value to abstention;
* outbound redaction (``core.redact``) uses the same phone-number detector.

The patterns over-match on purpose: a withheld harmless sentence costs a little recall, an
unverified fee or deadline shown as fact is a correctness failure. Bare numbers without
value context (list numbering, section numbers, course codes) are not high risk on their
own, so procedures and identifiers can still be quoted.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum


class ValueKind(StrEnum):
    CURRENCY = "currency"
    AMOUNT = "amount"  # large or grouped numbers, or a number in fee/payment context
    DATE = "date"
    RELATIVE_DATE = "relative_date"  # "tomorrow", "next Monday", "this semester"
    DURATION = "duration"  # "3 weeks", "one month", "within fifteen days"
    TIME_OF_DAY = "time_of_day"
    PERCENTAGE_OR_GRADE = "percentage_or_grade"
    ELIGIBILITY_CONDITION = "eligibility_condition"  # a threshold or limit on who qualifies
    EMAIL = "email"
    PHONE = "phone"
    URL = "url"
    NUMBER = "number"  # any digit; not high risk on its own
    WRITTEN_NUMBER = "written_number"  # "two", "hundred", "lakh"; not high risk on its own


# Kinds an excerpt or a query may not contain without structured verification.
HIGH_RISK_KINDS = frozenset(ValueKind) - {ValueKind.NUMBER, ValueKind.WRITTEN_NUMBER}


@dataclass(frozen=True)
class ValueMatch:
    kind: ValueKind
    fragment: str
    start: int
    end: int


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_UNIT = r"(?:minute|min|hour|hr|day|week|fortnight|month|semester|term|year|yr)s?"
_WORD_NUMBER = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|lakhs?|crores?)"
)
_QUANTITY = rf"(?:\d+(?:[.,]\d+)*|{_WORD_NUMBER}(?:[\s-]+{_WORD_NUMBER})*)"
_MONEY_WORDS = (
    r"(?:fees?|amount|charges?|costs?|tuition|deposit|fine|penalty|refund(?:able)?|payable|"
    r"pay|paid|payment|stipend|scholarship|price|rent|bill|dues|caution money|remuneration)"
)
_ELIGIBILITY_WORDS = (
    r"(?:eligib\w*|qualif\w*|criteria|criterion|minimum|maximum|at least|not less than|"
    r"not more than|not exceeding|no more than|cut-?off|age limit|aggregate|secured|"
    r"obtained|passed with)"
)

_PATTERNS: dict[ValueKind, re.Pattern[str]] = {
    ValueKind.CURRENCY: re.compile(
        r"₹|\$|€|£|\bRs\.?(?=\s|\d|$)|\bINR\b|\brupees?\b|/-", re.IGNORECASE
    ),
    ValueKind.AMOUNT: re.compile(
        r"\b\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b"  # 1,25,000 or 12,500
        r"|(?<![\w/.-])\d{4,}(?:\.\d+)?(?![\w/-])"  # 5000, but not a code or year range
        rf"|\b{_MONEY_WORDS}\b[^.\n]{{0,40}}?(?<![\w.,/-]){_QUANTITY}(?![\w/-])"
        rf"|(?<![\w.,/-])\d+(?:[.,]\d+)*\s*(?:only\b|lakhs?\b|crores?\b|k\b)",
        re.IGNORECASE,
    ),
    ValueKind.DATE: re.compile(
        rf"\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:\s*,?\s*\d{{2,4}})?\b"
        rf"|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b"
        rf"|\b{_MONTH}\s*,?\s*(?:19|20)\d{{2}}\b"
        rf"|\b(?:on|by|before|after|from|until|till)\s+{_WEEKDAY}\b",
        re.IGNORECASE,
    ),
    ValueKind.RELATIVE_DATE: re.compile(
        rf"\b(?:today|tonight|tomorrow|yesterday|day after tomorrow)\b"
        rf"|\b(?:next|this|coming|last|previous|following)\s+(?:{_WEEKDAY}|week|weekend|"
        rf"month|semester|term|year|academic year|session|working day)\b"
        rf"|\b(?:end|beginning|start|middle)\s+of\s+(?:the\s+)?(?:week|month|semester|term|year)\b",
        re.IGNORECASE,
    ),
    ValueKind.DURATION: re.compile(
        rf"\b(?:{_QUANTITY}|an?|half(?:\s+an?)?|single|couple\s+of|few|several)[\s-]+"
        rf"(?:working\s+|calendar\s+|academic\s+)?{_UNIT}\b(?!\s+scholars?)"
        rf"|\b{_UNIT}[\s-]long\b|\b(?:once|twice|thrice)\b",
        re.IGNORECASE,
    ),
    ValueKind.TIME_OF_DAY: re.compile(
        r"\b\d{1,2}[:.]\d{2}\s*(?:a\.?m\.?|p\.?m\.?|hrs?|noon)?(?!\d)"
        r"|\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)(?!\w)|\b(?:noon|midnight)\b",
        re.IGNORECASE,
    ),
    ValueKind.PERCENTAGE_OR_GRADE: re.compile(
        rf"\b\d+(?:\.\d+)?\s*%|\b{_QUANTITY}\s+(?:per\s*cent|percent)\b"
        rf"|\b(?:c?gpa|cpi|spi|grade point)\s*(?:of\s*)?\d",
        re.IGNORECASE,
    ),
    ValueKind.ELIGIBILITY_CONDITION: re.compile(
        rf"\b{_ELIGIBILITY_WORDS}\b[^.\n]{{0,50}}?(?<![\w.,/-]){_QUANTITY}(?![\w/-])"
        rf"|\b(?:age|aged)\s+(?:below|under|above|over|between|of|not exceeding)\b"
        rf"|\b(?:below|under|above|over)\s+(?:the\s+age\s+of\s+)?{_QUANTITY}\s+years\b",
        re.IGNORECASE,
    ),
    ValueKind.EMAIL: re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ValueKind.URL: re.compile(
        r"https?://\S+|\bwww\.\S+"
        r"|(?<![@\w.-])[\w-]+(?:\.[\w-]+)*\.(?:edu|ac\.in|in|com|org|gov|net)\b(?!@)",
        re.IGNORECASE,
    ),
    ValueKind.NUMBER: re.compile(r"\d+"),
    ValueKind.WRITTEN_NUMBER: re.compile(rf"\b{_WORD_NUMBER}\b", re.IGNORECASE),
}

# Phone numbers: a run of digits with optional +country code, parentheses and separators,
# accepted when its digit count is that of an Indian mobile or landline number. Dates
# (8 digits), year ranges, grouped amounts (commas are not separators) and 9-digit roll
# numbers do not qualify.
_PHONE_RUN = re.compile(
    r"(?<![\w+])(?:\+\s?\d{1,3}[\s.-]?)?\(?\d{2,5}\)?(?:[\s.-]?\(?\d{2,5}\)?){1,4}(?![\w])"
)


def _phone_ok(run: str) -> bool:
    digits = re.sub(r"\D", "", run)
    if run.lstrip().startswith("+"):
        return 10 <= len(digits) <= 13
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    if len(digits) == 10:
        return digits[0] in "6789" or digits[0] == "0"
    return len(digits) == 11 and digits[0] == "0"


def phone_spans(text: str) -> Iterator[tuple[int, int]]:
    """Spans of phone-number-shaped digit runs in ``text``."""
    for m in _PHONE_RUN.finditer(text):
        if _phone_ok(m.group(0)):
            start, end = m.span()
            while end > start and text[end - 1] in " .-":
                end -= 1
            yield start, end


def find_values(text: str, kinds: frozenset[ValueKind] | None = None) -> tuple[ValueMatch, ...]:
    """Every value of the requested kinds (all kinds by default), in text order."""
    wanted = frozenset(ValueKind) if kinds is None else kinds
    found = [
        ValueMatch(kind, m.group(0), m.start(), m.end())
        for kind, pattern in _PATTERNS.items()
        if kind in wanted
        for m in pattern.finditer(text)
    ]
    if ValueKind.PHONE in wanted:
        found.extend(ValueMatch(ValueKind.PHONE, text[s:e], s, e) for s, e in phone_spans(text))
    return tuple(sorted(found, key=lambda v: (v.start, list(ValueKind).index(v.kind))))


def high_risk_kinds(text: str) -> tuple[ValueKind, ...]:
    """The high-risk value kinds present in ``text``, in declaration order (empty when none)."""
    present = {v.kind for v in find_values(text, HIGH_RISK_KINDS)}
    return tuple(k for k in ValueKind if k in present)
