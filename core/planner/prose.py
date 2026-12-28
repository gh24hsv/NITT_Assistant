"""LLM connecting prose: prompt assembly, parsing and verification (I8-I11).

The model sees the redacted question and the packed evidence passages labelled ``[E1]``,
``[E2]`` ... and must end every sentence with the markers of the passages that state it.
The server then:

1. checks provenance: every marker names a packed passage of the pinned snapshot;
2. lints each sentence (no digits, amounts, dates, contacts, URLs or absence claims; I8, I11);
3. checks each sentence's support against the passages it cites (``ClaimChecker``);
4. maps passage markers to server-resolved source markers.

Sentences that fail 3 are dropped; a lint or provenance failure re-prompts once, then the
caller falls back to the extractive answer. Nothing unverified is returned (I10).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from contracts.evidence import EvidenceItem
from core.budget import RequestBudget, check_deadline
from core.labels import source_label
from core.redact import Redaction, redact
from core.verify import ClaimChecker, ClaimVerdict, Support, lint_prose

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
_MARKER = re.compile(r"\[E(\d{1,2})\]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
_SENTENCE = re.compile(r"(?<=\])\s+|(?<=[.!?])\s+(?=[A-Z])")


class ProseUnavailableError(RuntimeError):
    """The prose model could not be called (no key, HTTP error, budget exhausted)."""


class ProseGenerator(Protocol):
    model_id: str

    def generate(self, system: str, user: str, budget: RequestBudget) -> str: ...


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user_template: str


def load_prompt(version: str) -> Prompt:
    text = (PROMPTS / f"{version}.md").read_text()
    _, front, body = text.split("---", 2)
    declared = re.search(r"^version:\s*(\S+)", front, re.MULTILINE)
    if declared is None or declared.group(1) != version:
        raise ValueError(f"prompt file does not declare version {version}")
    system = body.split("## system", 1)[1].split("## user", 1)[0].strip()
    user = body.split("## user", 1)[1].strip()
    return Prompt(version, system, user)


def evidence_block(items: list[EvidenceItem], groups: list[str] | None = None) -> Redaction:
    """The packed passages as the model sees them, with redaction counts. Titles, headings
    and text are redacted (I14): retrieved documents can contain phone numbers, e-mail
    addresses or roll numbers, and this text leaves the machine. ``groups`` names, per
    passage, the part of the question it was retrieved for (a quote of the question)."""
    parts = []
    for i, item in enumerate(items, 1):
        title = source_label(item.citation.title, item.citation.canonical_url)
        part = f" | retrieved for: {groups[i - 1]}" if groups else ""
        parts.append(f"[E{i}] {title} | {item.header}{part}\n{item.text}")
    return redact("\n\n".join(parts))


def outbound(text: str) -> Redaction:
    """Final redaction of a whole message immediately before it is sent to an external
    model, so retry feedback and any future prompt part are covered as well."""
    return redact(text)


@dataclass(frozen=True)
class ProseSentence:
    text: str  # without markers
    evidence: tuple[int, ...]  # 0-based indices into the packed items


@dataclass
class ProseCheck:
    sentences: list[ProseSentence] = field(default_factory=list)
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # lint/provenance: re-prompt
    insufficient: bool = False


def _quote(body: str) -> str:
    """A fragment of model output for retry feedback and traces, redacted (I14)."""
    return repr(redact(body).text[:80])


def parse_and_check(raw: str, items: list[EvidenceItem], checker: ClaimChecker) -> ProseCheck:
    out = ProseCheck()
    text = raw.strip()
    if text.upper().rstrip(".") == "INSUFFICIENT":
        out.insufficient = True
        return out
    for chunk in _SENTENCE.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        markers = [int(m) for m in _MARKER.findall(chunk)]
        body = _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(_MARKER.sub(" ", chunk).split()))
        if not body:
            continue
        if not markers:
            out.problems.append(f"sentence without an evidence marker: {_quote(body)}")
            continue
        if any(m < 1 or m > len(items) for m in markers):
            out.problems.append(f"marker outside the evidence list: {markers}")
            continue
        lint = lint_prose(body)
        if not lint.ok:
            rules = sorted({v.rule for v in lint.violations})
            out.problems.append(f"{', '.join(rules)} in {_quote(body)}")
            continue
        idx = tuple(dict.fromkeys(m - 1 for m in markers))
        check_deadline("claim verification")  # each check is one uninterruptible pass
        verdict = checker.check(body, [items[i] for i in idx])
        out.verdicts.append(verdict)
        if verdict.support is Support.SUPPORTED:
            out.sentences.append(ProseSentence(body, idx))
    return out
