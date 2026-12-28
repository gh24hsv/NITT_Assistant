"""Batched model inference: dense embeddings and cross-encoders.

``DenseEmbedder`` loads the exact weights named by an ``EmbeddingSpec`` (model id and
Hugging Face commit) from the local cache only: it never downloads at run time, and it
refuses to start when the cached revision differs from the spec. ``CrossEncoder`` does the
same for the reranker and the NLI verifier.
"""

from __future__ import annotations

import os
import time
from typing import Any

from config.answer import NLISettings, RerankSettings
from contracts.representation import EmbeddingSpec
from core.verify import NLIChecker


class ModelUnavailableError(RuntimeError):
    """The pinned weights are not in the local cache."""


def _device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return requested


class TokenCounter:
    """Counts the embedder's input tokens for (header, body) with the pinned tokenizer only
    (no model weights), so the chunker can bound chunks by what the embedder sees."""

    def __init__(self, spec: EmbeddingSpec) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer

        self.spec = spec
        self.name = f"{spec.model_id}@{spec.model_revision}"
        try:
            self._tok: Any = AutoTokenizer.from_pretrained(
                spec.model_id, revision=spec.model_revision, local_files_only=True
            )
        except OSError as exc:
            raise ModelUnavailableError(f"{self.name} tokenizer is not in the local cache") from exc

    def __call__(self, header: str, body: str) -> int:
        text = self.spec.input_template.format(header=header, body=body)
        return len(self._tok(text, add_special_tokens=True)["input_ids"])


class DenseEmbedder:
    """Encodes documents and queries into normalised vectors with one pinned model."""

    def __init__(
        self,
        spec: EmbeddingSpec,
        device: str = "auto",
        batch_size: int = 16,
        half_precision: bool = False,
    ) -> None:
        """``half_precision`` (runtime only, query encoding at serving time): float16 weights
        halve memory; the output is cast back to float32 and normalised."""
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download during ingest or serving
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.spec = spec
        self.config_hash = spec.config_hash()
        self.batch_size = batch_size
        self.device = _device(device)
        started = time.perf_counter()
        try:
            self._tok: Any = AutoTokenizer.from_pretrained(
                spec.model_id, revision=spec.model_revision, local_files_only=True
            )
            model: Any = AutoModel.from_pretrained(
                spec.model_id, revision=spec.model_revision, local_files_only=True
            )
        except OSError as exc:
            raise ModelUnavailableError(
                f"{spec.model_id}@{spec.model_revision} is not in the local model cache"
            ) from exc
        if half_precision:
            model = model.half()
        self.half_precision = half_precision
        self._model = model.eval().to(self.device)
        self._torch = torch
        self.load_seconds = round(time.perf_counter() - started, 2)
        if spec.params.get("pooling", "cls") != "cls":
            raise ValueError("only CLS pooling is implemented (BGE-M3 dense)")
        self.truncated = 0  # inputs longer than max_input_tokens, counted per instance

    def _encode(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            full = self._tok(batch, add_special_tokens=True)["input_ids"]
            self.truncated += sum(len(ids) > self.spec.max_input_tokens for ids in full)
            enc = self._tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.spec.max_input_tokens,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                vec = self._model(**enc).last_hidden_state[:, 0].float()
                if self.spec.normalized:
                    vec = torch.nn.functional.normalize(vec, dim=-1)
            out.extend(vec.float().cpu().tolist())
        if out and len(out[0]) != self.spec.dims:
            raise ValueError(f"model returned {len(out[0])} dims, spec says {self.spec.dims}")
        return out

    def embed_documents(self, headers: list[str], bodies: list[str]) -> list[list[float]]:
        texts = [
            self.spec.input_template.format(header=h, body=b)
            for h, b in zip(headers, bodies, strict=True)
        ]
        return self._encode(texts)

    def encode_query(self, query: str) -> list[float]:
        return self._encode([query])[0]


class CrossEncoder:
    """A pinned sequence-pair classifier (reranker or NLI), cached weights only."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = f"{model_id}@{revision}"
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = _device(device)
        started = time.perf_counter()
        try:
            self._tok: Any = AutoTokenizer.from_pretrained(
                model_id, revision=revision, local_files_only=True
            )
            model: Any = AutoModelForSequenceClassification.from_pretrained(
                model_id, revision=revision, local_files_only=True
            )
        except OSError as exc:
            raise ModelUnavailableError(f"{self.name} is not in the local model cache") from exc
        self._model = model.eval().to(self.device)
        self.labels: dict[int, str] = {int(k): v for k, v in model.config.id2label.items()}
        self._torch = torch
        self.load_seconds = round(time.perf_counter() - started, 2)

    def logits(
        self, pairs: list[tuple[str, str]], truncate: str = "only_first"
    ) -> list[list[float]]:
        """``truncate`` names the side that may be cut to ``max_length`` (never both)."""
        torch = self._torch
        out: list[list[float]] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            enc = self._tok(
                [a for a, _ in batch],
                [b for _, b in batch],
                padding=True,
                truncation=truncate,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                out.extend(self._model(**enc).logits.float().cpu().tolist())
        return out


class NLIModel:
    """Entailment probabilities for (premise, hypothesis) pairs."""

    def __init__(self, encoder: CrossEncoder) -> None:
        self._ce = encoder
        self.name = encoder.name
        wanted = {"entailment", "neutral", "contradiction"}
        if set(encoder.labels.values()) != wanted:
            raise ValueError(f"{encoder.name} labels {encoder.labels} are not NLI labels")

    def __call__(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import math

        probs = []
        # premise first: only the premise may be truncated, never the claim
        for row in self._ce.logits(pairs, truncate="only_first"):
            peak = max(row)
            exp = [math.exp(x - peak) for x in row]
            total = sum(exp)
            probs.append({self._ce.labels[i]: e / total for i, e in enumerate(exp)})
        return probs


class Reranker:
    """Relevance scores for (query, passage) pairs; higher is more relevant."""

    def __init__(self, encoder: CrossEncoder) -> None:
        self._ce = encoder
        self.name = encoder.name

    def score(self, query: str, passages: list[str]) -> list[float]:
        # (query, passage) as trained; only the passage may be truncated
        pairs = [(query, p) for p in passages]
        return [row[0] for row in self._ce.logits(pairs, truncate="only_second")]


def build_nli_checker(cfg: NLISettings) -> NLIChecker:
    """The configured NLI claim checker (``config.answer.NLISettings``)."""
    ce = CrossEncoder(cfg.model_id, cfg.model_revision, cfg.device, cfg.max_length, cfg.batch_size)
    return NLIChecker(
        NLIModel(ce),
        entailment_threshold=cfg.entailment_threshold,
        contradiction_threshold=cfg.contradiction_threshold,
        window_chars=cfg.premise_window_chars,
    )


def build_reranker(cfg: RerankSettings) -> Reranker:
    """The configured cross-encoder reranker (``config.answer.RerankSettings``)."""
    return Reranker(
        CrossEncoder(cfg.model_id, cfg.model_revision, cfg.device, cfg.max_length, cfg.batch_size)
    )
