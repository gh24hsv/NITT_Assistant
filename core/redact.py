"""Redaction of personal identifiers before logging or any external call (I14).

Replaces e-mail addresses, phone numbers and NIT Trichy roll numbers with typed markers.
It is deliberately greedy for phone- and roll-shaped digit runs: a redacted
non-identifier costs little, a leaked identifier is a release blocker. Phone numbers are
detected by ``core.values.phone_spans`` (shared with the excerpt guard), which accepts
country codes, parentheses and space, dot or hyphen separators. Amounts written with
digit grouping (1,25,000) are not phone- or roll-shaped and are kept.

Applied to the user's question on arrival and, at the outbound boundary, to every message
sent to an external model (retrieved evidence, headings and retry feedback included).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.values import phone_spans

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Roll numbers: 9 digits (e.g. 106121001), optionally with a 2-6 letter prefix.
_ROLL = re.compile(r"(?<![\w,.])(?:[A-Za-z]{2,6})?\d{9}(?!\w|[,.]\d)")


@dataclass(frozen=True)
class Redaction:
    text: str
    counts: dict[str, int]


def _redact_phones(text: str) -> tuple[str, int]:
    spans = list(phone_spans(text))
    for start, end in reversed(spans):
        text = f"{text[:start]}[PHONE]{text[end:]}"
    return text, len(spans)


def redact(text: str) -> Redaction:
    counts = {"email": 0, "phone": 0, "roll_number": 0}

    def sub(pattern: re.Pattern[str], marker: str, key: str, value: str) -> str:
        def repl(_: re.Match[str]) -> str:
            counts[key] += 1
            return marker

        return pattern.sub(repl, value)

    out = sub(_EMAIL, "[EMAIL]", "email", text)
    out, counts["phone"] = _redact_phones(out)
    out = sub(_ROLL, "[ROLL_NO]", "roll_number", out)
    return Redaction(out, counts)
