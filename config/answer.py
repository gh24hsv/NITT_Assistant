"""Online answer settings, read from the environment (prefix ``NITT_ANSWER_``).

Nested settings use a double underscore: ``NITT_ANSWER_RERANK__ENABLED=false``,
``NITT_ANSWER_NLI__DEVICE=cpu``. Runtime choices here (devices, precision, enabling the
reranker or prose) never change stored representations: the query encoder is still checked
against the snapshot's embedding configuration before use.

Thresholds are defaults chosen on the development queries (drafted, not manually verified);
see docs/design-decisions.md and docs/evaluation.md.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CrossEncoderSettings(BaseModel):
    """A local cross-encoder pinned to a Hugging Face commit; loaded from the cache only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_revision: str
    max_length: int = Field(default=512, gt=0)
    batch_size: int = Field(default=8, gt=0)
    device: Literal["auto", "cpu", "mps"] = "auto"

    def identity(self) -> str:
        return f"{self.model_id}@{self.model_revision[:12]}"


class NLISettings(CrossEncoderSettings):
    """Entailment verifier for explanatory claims."""

    # Apache-2.0; 184M parameters; MNLI-mismatched about 90% (model card).
    model_id: str = "cross-encoder/nli-deberta-v3-base"
    model_revision: str = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
    # A claim is supported when some window of a cited passage entails it with at least
    # this probability and no window contradicts it with at least contradiction_threshold.
    entailment_threshold: float = Field(default=0.8, gt=0, le=1)
    contradiction_threshold: float = Field(default=0.5, gt=0, le=1)
    premise_window_chars: int = Field(default=1200, gt=100)  # stays under 512 tokens with the claim
    # CPU keeps the GPU's unified memory for BGE-M3: on the 8 GB development machine both on
    # MPS made query encoding page (4-12 s instead of ~50 ms), measured 2026-12-07.
    device: Literal["auto", "cpu", "mps"] = "cpu"


class RerankSettings(CrossEncoderSettings):
    """Cross-encoder reranker over the fused, eligible candidates."""

    # Apache-2.0; 22.7M parameters; MS MARCO passage ranking.
    model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model_revision: str = "c5ee24cb16019beea0893ab7796b1df96625c6b8"
    enabled: bool = True
    pool: int = Field(default=30, gt=0)  # fused candidates reranked (spec: top 40 eligible)
    passage_chars: int = Field(default=1500, gt=0)
    # "auto" = MPS when available: 22.7M parameters (~90 MB); 30 passages took a median 135 ms
    # on MPS vs 723 ms on CPU (same scores to 4 decimals).
    device: Literal["auto", "cpu", "mps"] = "auto"
    # Reranking is skipped when less than this remains of the request deadline.
    min_seconds_left: float = Field(default=3.0, ge=0)


class AnswerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NITT_ANSWER_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # False: never call the prose model, even with an API key (verbatim excerpts only, and
    # the NLI model is not loaded).
    prose_enabled: bool = True

    retrieval_k: int = Field(default=8, gt=0)
    # Evidence budget for the prose prompt: evidence <= 4k tokens of a <= 6k-token input.
    evidence_token_budget: int = Field(default=3500, gt=0)
    max_chunks_per_document: int = Field(default=2, gt=0)
    # Sufficiency gate for the text path: the best dense cosine must reach this, and
    # at least one excerpt sentence must cover min_sentence_overlap of the question's terms.
    min_top_dense_cosine: float = Field(default=0.6, ge=-1, le=1)
    min_sentence_overlap: float = Field(default=0.5, gt=0, le=1)
    max_excerpts: int = Field(default=4, gt=0)
    max_excerpt_chars: int = Field(default=700, gt=0)
    max_link_sources: int = Field(default=3, gt=0)
    claim_support_threshold: float = Field(default=0.75, gt=0, le=1)  # lexical comparison only
    # One deadline per request (core.budget); the API answers with a timeout error at
    # request_deadline_s + response_grace_s even if a model pass is still running.
    request_deadline_s: float = Field(default=12.0, gt=0)
    response_grace_s: float = Field(default=3.0, ge=0)
    # Prose is not attempted when less than this remains of the request deadline.
    min_seconds_for_prose: float = Field(default=4.0, gt=0)
    prompt_version: str = "answer-v1"
    # Semantic query planner (core.planner.semantic): one schema-constrained call for
    # comparisons and multi-part or multi-constraint questions only (core.planner.rules).
    planner_enabled: bool = True
    planner_timeout_s: float = Field(default=3.0, gt=0)
    # The planner is skipped when less than this remains: retrieval, rerank and prose come first.
    min_seconds_for_planner: float = Field(default=8.0, gt=0)
    # Evidence groups of one question (compared items, parts) share evidence_token_budget
    # equally; each group keeps at least this many tokens.
    min_group_tokens: int = Field(default=800, gt=0)
    # Online query encoder, runtime only. float16 on MPS: 1.13 GB instead of about
    # 2.3 GB, 30 ms per query, cosine >= 0.999999 to float32 on all 44 development queries.
    # float32 beside the NLI model made the 8 GB machine swap (query encoding 1-12 s).
    query_encoder_device: Literal["auto", "cpu", "mps"] = "auto"
    query_encoder_half_precision: bool = True
    nli: NLISettings = Field(default_factory=NLISettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
