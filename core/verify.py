"""Verifier: placeholders, prose lint, provenance and claim checks (I8-I11).

* ``lint_prose`` rejects LLM prose that contains an exact value of any kind
  (``core.values``: numbers, amounts, dates, relative dates, durations, eligibility
  thresholds, contacts, URLs) outside a placeholder, or that claims the website lacks
  something (I11).
* ``render`` fills placeholders from server-verified values only; an unknown placeholder is
  an error, never left in the output or filled by the LLM.
* ``check_provenance`` accepts only evidence ids returned for the pinned snapshot (I2).
* ``ClaimChecker`` is the interface for explanatory-claim support; ``NLIChecker`` implements
  it with an entailment model against the cited passages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from contracts.evidence import EvidenceItem
from core.values import find_values, high_risk_kinds

PLACEHOLDER = re.compile(r"\{\{([a-z][a-z0-9_]*)\.(value|cite)\}\}")

_REDACTION_MARKER = re.compile(r"\[(?:EMAIL|PHONE|ROLL_NO)\]")
_ABSENCE_CLAIM = re.compile(
    r"\b(?:website|site|nitt\.edu|institute)\b[^.]{0,40}\b(?:does not|doesn't|did not|"
    r"has no|have no|lacks?)\b|\bnot (?:available|mentioned|listed|published) (?:on|in) the "
    r"(?:website|site)\b|\bno information (?:on|in) the (?:website|site)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LintViolation:
    rule: str
    fragment: str


@dataclass(frozen=True)
class LintResult:
    violations: tuple[LintViolation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def lint_prose(text: str) -> LintResult:
    """Check LLM prose before rendering. Placeholders are removed before the value checks."""
    outside = PLACEHOLDER.sub(" ", text)
    violations = [LintViolation(v.kind.value, v.fragment) for v in find_values(outside)]
    violations.extend(
        LintViolation("absence_claim", m.group(0)) for m in _ABSENCE_CLAIM.finditer(text)
    )
    violations.extend(
        LintViolation("redaction_marker", m.group(0)) for m in _REDACTION_MARKER.finditer(text)
    )
    if "{{" in outside or "}}" in outside:
        violations.append(LintViolation("malformed_placeholder", "{{"))
    return LintResult(tuple(violations))


@dataclass(frozen=True)
class VerifiedValue:
    """A value computed and verified by code, with its server-built citation marker."""

    value: str
    cite: str  # e.g. "[1]"; the citation list itself is rendered from EvidenceItem.citation
    evidence_ids: tuple[str, ...]


class RenderError(ValueError):
    """Prose references a placeholder that has no verified value."""


def render(prose: str, values: Mapping[str, VerifiedValue]) -> str:
    def fill(match: re.Match[str]) -> str:
        name, field = match.group(1), match.group(2)
        if name not in values:
            raise RenderError(f"no verified value for placeholder {name!r}")
        verified = values[name]
        return verified.value if field == "value" else verified.cite

    return PLACEHOLDER.sub(fill, prose)


class ProvenanceError(ValueError):
    """A cited evidence id was not returned for the pinned snapshot."""


def check_provenance(cited: Iterable[str], returned: Iterable[EvidenceItem]) -> None:
    allowed = {item.evidence_id for item in returned}
    unknown = sorted(set(cited) - allowed)
    if unknown:
        raise ProvenanceError(f"evidence not in the pinned snapshot's results: {unknown}")


class Support(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"  # treated as unsupported for display (I10)
    CONTRADICTED = "contradicted"  # the cited evidence states the opposite


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    evidence_ids: tuple[str, ...]
    support: Support
    score: float | None = None
    detail: str | None = None  # e.g. the best window's label probabilities


class ClaimChecker(Protocol):
    """Checks atomic explanatory claims, as rendered, against their cited evidence text."""

    version: str

    def check(self, claim: str, evidence: list[EvidenceItem]) -> ClaimVerdict: ...


# --- excerpt guard and lexical claim support ---------------------------------------


def high_risk_values(text: str) -> tuple[str, ...]:
    """Kinds of high-risk value present in ``text`` (empty when none). Excerpt sentences
    that contain one are withheld: no structured fact verifies them yet, and unverified
    high-risk values are never shown as quoted substitutes."""
    return tuple(k.value for k in high_risk_kinds(text))


_WORD = re.compile(r"[a-z][a-z0-9]+")
_STOP = (
    "a an and are as at be been being by can could do does did for from has have had how i if"
    " in into is it its may me might must my no nor not of on or our shall should so such than"
    " that the their them then there these they this those to under up upon us was we were"
    " what when where which while who whom whose why will with would you your also any each"
    " about after all before both during further more most other over same some only own"
    " here very just"
)
STOPWORDS = frozenset(_STOP.split())


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return word


def content_terms(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS}


class LexicalSupportChecker:
    """Conservative explanatory-claim check: a claim is supported when at least
    ``threshold`` of its content terms occur in the cited evidence text.

    This is a lexical entailment *proxy*, not NLI: it can pass a claim that rearranges
    supported words into an unsupported statement, and fails paraphrases. It was the first
    claim check and is kept as a comparison for ``NLIChecker``; it only ever removes prose.
    """

    version = "lexical-support-v1"

    def __init__(self, threshold: float = 0.75, min_terms: int = 2) -> None:
        self.threshold = threshold
        self.min_terms = min_terms

    def check(self, claim: str, evidence: list[EvidenceItem]) -> ClaimVerdict:
        ids = tuple(e.evidence_id for e in evidence)
        terms = content_terms(PLACEHOLDER.sub(" ", claim))
        if not evidence or len(terms) < self.min_terms:
            return ClaimVerdict(claim, ids, Support.UNCERTAIN, None)
        support_terms: set[str] = set()
        for item in evidence:
            support_terms |= content_terms(f"{item.header} {item.text}")
        score = len(terms & support_terms) / len(terms)
        verdict = Support.SUPPORTED if score >= self.threshold else Support.UNSUPPORTED
        return ClaimVerdict(claim, ids, verdict, round(score, 3))


# --- entailment checker ------------------------------------------------------------


class Entailer(Protocol):
    """(premise, hypothesis) pairs -> probabilities of entailment, neutral, contradiction."""

    name: str

    def __call__(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class VerifierUnavailableError(RuntimeError):
    """The claim checker could not run; the caller falls back to verified excerpts."""


_PREMISE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def premise_windows(item: EvidenceItem, max_chars: int) -> list[str]:
    """The cited passage as NLI premises: whole sentences/lines packed into windows of at
    most ``max_chars``, each prefixed with the passage's heading path for context."""
    head = f"{item.header}: "
    budget = max(100, max_chars - len(head))
    windows: list[str] = []
    current = ""
    for unit in (u.strip() for u in _PREMISE_SPLIT.split(item.text)):
        if not unit:
            continue
        while len(unit) > budget:  # one very long unit: hard split, never dropped
            if current:
                windows.append(current)
                current = ""
            windows.append(unit[:budget])
            unit = unit[budget:]
        if current and len(current) + 1 + len(unit) > budget:
            windows.append(current)
            current = ""
        current = f"{current} {unit}".strip()
    if current:
        windows.append(current)
    return [head + w for w in windows] or [head.strip()]


class NLIChecker:
    """Explanatory-claim support by natural language inference.

    The rendered claim (markers removed) is the hypothesis; each window of each cited
    passage is a premise. The claim is SUPPORTED when some window entails it with at least
    ``entailment_threshold`` and no window contradicts it with at least
    ``contradiction_threshold``; CONTRADICTED when a window contradicts it; otherwise
    UNSUPPORTED (neutral). It never authorises an exact value: values are rejected by the
    lint before this runs, and high-risk questions never reach the prose path.
    """

    def __init__(
        self,
        entail: Entailer,
        *,
        entailment_threshold: float,
        contradiction_threshold: float,
        window_chars: int,
    ) -> None:
        self._entail = entail
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.window_chars = window_chars
        self.version = (
            f"nli:{entail.name}:e{entailment_threshold}:c{contradiction_threshold}:w{window_chars}"
        )

    def check(self, claim: str, evidence: list[EvidenceItem]) -> ClaimVerdict:
        ids = tuple(e.evidence_id for e in evidence)
        hypothesis = " ".join(PLACEHOLDER.sub(" ", claim).split())
        if not evidence or not hypothesis:
            return ClaimVerdict(claim, ids, Support.UNCERTAIN)
        premises = [w for item in evidence for w in premise_windows(item, self.window_chars)]
        try:
            probs = self._entail([(p, hypothesis) for p in premises])
        except Exception as exc:  # a model failure must never pass a claim
            raise VerifierUnavailableError(f"{type(exc).__name__}: {exc}") from exc
        best = max(probs, key=lambda p: p["entailment"])
        worst = max(probs, key=lambda p: p["contradiction"])
        detail = (
            f"entail={best['entailment']:.3f} neutral={best['neutral']:.3f}"
            f" max_contradiction={worst['contradiction']:.3f} windows={len(premises)}"
        )
        if worst["contradiction"] >= self.contradiction_threshold:
            support = Support.CONTRADICTED
        elif best["entailment"] >= self.entailment_threshold:
            support = Support.SUPPORTED
        else:
            support = Support.UNSUPPORTED
        return ClaimVerdict(claim, ids, support, round(best["entailment"], 3), detail)
