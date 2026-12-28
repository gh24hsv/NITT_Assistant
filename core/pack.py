"""Evidence packing under the prompt budget.

Chunks are kept whole: the chunker already keeps dependency units (a step list with its
condition, a table with its header and footnotes) inside one chunk, so packing never cuts
one apart. Items are taken in retrieval order, with at most ``max_per_document`` chunks per
document (redundancy penalty) and an approximate token budget. Slot-driven packing (fill
distinct high-risk slots first) arrives with the query contract's slots.
"""

from __future__ import annotations

import math

from contracts.evidence import EvidenceItem


def estimate_tokens(text: str) -> int:
    """Approximate LLM tokens: about 3.5 characters each for this English corpus, rounded
    up. An estimate for budgeting only; the provider's usage is charged afterwards."""
    return math.ceil(len(text) / 3.5)


def pack(items: list[EvidenceItem], token_budget: int, max_per_document: int) -> list[EvidenceItem]:
    packed: list[EvidenceItem] = []
    per_doc: dict[int, int] = {}
    seen_text: set[str] = set()
    used = 0
    for item in items:
        doc = int(item.citation.doc_version_id)
        key = " ".join(item.text.split())
        if per_doc.get(doc, 0) >= max_per_document or key in seen_text:
            continue
        cost = estimate_tokens(f"{item.header}\n{item.text}")
        if used + cost > token_budget:
            continue
        packed.append(item)
        per_doc[doc] = per_doc.get(doc, 0) + 1
        seen_text.add(key)
        used += cost
    return packed
