"""FastAPI application: the online engine over HTTP (I2, I10, I14).

    uv run uvicorn api.app:app --host 127.0.0.1 --port 8000

* ``POST /api/ask`` returns one verified ``Answer`` as JSON.
* ``POST /api/ask/stream`` is server-sent events: ``status`` events at once, then one
  ``section`` event per verified section, then ``citations`` and ``done``. Only
  verified material is ever sent (I10); nothing is streamed while it is being produced.
* ``GET /api/health`` reports the pinned snapshot, its size and the configured models.
* ``GET /`` serves the chat page.

A request that has not finished ``response_grace_s`` after its deadline gets a timeout
error. Its worker thread may still be inside a model forward pass, which cannot be
interrupted; it ends at the next deadline check (docs/architecture.md, "Request budget").

Each request opens one read-only connection as the least-privilege ``app`` login, pins the
current snapshot once and passes it to the engine (I2). Logs carry telemetry only (route,
timings, redaction counts), never question text.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.answer import AnswerSettings
from config.ingest import IngestSettings
from config.llm import LLMRole, get_llm_settings
from contracts.answer import Answer
from contracts.evidence import EvidenceItem
from core.budget import acquire_within_deadline
from core.operators.search_text import PassageReranker
from core.planner.engine import EngineDeps, answer_question, plan_view
from core.planner.prose import ProseGenerator, ProseUnavailableError
from core.planner.semantic import PlannerModel
from core.snapshot import get_snapshot, pin_current_snapshot
from core.verify import ClaimChecker, ClaimVerdict
from db.connection import connect

log = logging.getLogger("nitt.api")
STATIC = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 500


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class _SerialEncoder:
    """One embedding model instance shared by request threads, used one call at a time.

    The three wrappers wait for their model no longer than the current request's deadline
    (``core.budget.acquire_within_deadline``)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.config_hash: str = inner.config_hash

    def encode_query(self, query: str) -> list[float]:
        acquire_within_deadline(self._lock)
        try:
            result: list[float] = self._inner.encode_query(query)
            return result
        finally:
            self._lock.release()


class _SerialChecker:
    """The NLI checker shared by request threads, one call at a time."""

    def __init__(self, inner: ClaimChecker) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.version = inner.version

    def check(self, claim: str, evidence: list[EvidenceItem]) -> ClaimVerdict:
        acquire_within_deadline(self._lock)
        try:
            return self._inner.check(claim, evidence)
        finally:
            self._lock.release()


class _SerialReranker:
    """The cross-encoder reranker shared by request threads, one call at a time."""

    def __init__(self, inner: PassageReranker) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.name = inner.name

    def score(self, query: str, passages: list[str]) -> list[float]:
        acquire_within_deadline(self._lock)
        try:
            return self._inner.score(query, passages)
        finally:
            self._lock.release()


class _State:
    def __init__(self) -> None:
        self.deps: EngineDeps | None = None
        self.model_info: dict[str, Any] = {}


state = _State()


def _load() -> None:
    from workers.inference import (  # heavy import: torch + transformers
        DenseEmbedder,
        ModelUnavailableError,
        build_nli_checker,
        build_reranker,
    )
    from workers.llm import GroqProse, GroqStructured

    emb = IngestSettings().embedding
    settings = AnswerSettings()
    llm = get_llm_settings()
    encoder = DenseEmbedder(
        emb.spec(),
        device=settings.query_encoder_device,
        batch_size=1,
        half_precision=settings.query_encoder_half_precision,
    )
    encoder.encode_query("warm-up")
    prose: ProseGenerator | None = None
    checker: ClaimChecker | None = None
    if not settings.prose_enabled:
        prose_status = "disabled in config (NITT_ANSWER_PROSE_ENABLED=false)"
    else:
        try:
            prose = GroqProse(llm)
            prose_status = "configured (availability checked per request)"
        except ProseUnavailableError as exc:
            prose_status = f"not configured: {exc}"
    if prose is not None:
        try:
            checker = _SerialChecker(build_nli_checker(settings.nli))
        except ModelUnavailableError as exc:  # fail closed: no checker, no prose
            prose_status = f"disabled: claim checker unavailable ({exc})"
            prose = None
    planner: PlannerModel | None = None
    if not settings.planner_enabled:
        planner_status = "disabled in config (NITT_ANSWER_PLANNER_ENABLED=false)"
    else:
        try:
            planner = GroqStructured(llm)
            planner_status = "configured (invoked only for complex questions)"
        except ProseUnavailableError as exc:
            planner_status = f"not configured: {exc}"
    reranker: PassageReranker | None = None
    rerank_status = "disabled in config"
    if settings.rerank.enabled:
        try:
            reranker = _SerialReranker(build_reranker(settings.rerank))
            rerank_status = reranker.name
        except ModelUnavailableError as exc:  # retrieval keeps the fused order
            rerank_status = f"unavailable ({exc})"
    state.deps = EngineDeps(
        encoder=_SerialEncoder(encoder),
        prose=prose,
        settings=settings,
        budget=llm.budget,
        checker=checker,
        reranker=reranker,
        planner=planner,
    )
    state.model_info = {
        "embedding": f"{emb.model_id}@{emb.model_revision[:12]}",
        "embedding_device": encoder.device,
        "prose_model": llm.model_for(LLMRole.ANSWER).model_id,
        "prose": prose_status,
        "claim_checker": checker.version if checker else None,
        "reranker": rerank_status,
        "planner_model": llm.model_for(LLMRole.QUERY_CONTRACT).model_id,
        "planner": planner_status,
        "request_deadline_s": settings.request_deadline_s,
    }
    log.info("models loaded: %s", state.model_info)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await run_in_threadpool(_load)
    yield


app = FastAPI(title="NITT Assistant (unofficial)", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


async def _answer_within_limit(question: str) -> Answer:
    if state.deps is None:
        raise HTTPException(503, "models are still loading")
    cfg = state.deps.settings
    try:
        return await asyncio.wait_for(
            run_in_threadpool(_answer, question),
            timeout=cfg.request_deadline_s + cfg.response_grace_s,
        )
    except TimeoutError:
        log.warning("request exceeded %.1f s", cfg.request_deadline_s + cfg.response_grace_s)
        raise HTTPException(504, "The request took too long. Please retry.") from None


def _answer(question: str) -> Answer:
    if state.deps is None:
        raise HTTPException(503, "models are still loading")
    with connect(role="app") as conn:
        conn.read_only = True
        snapshot = pin_current_snapshot(conn)
        answer = answer_question(conn, snapshot, question, state.deps)
        conn.rollback()
    t = answer.trace
    plan = plan_view(t)
    log.info(
        "route=%s snapshot=%s total_ms=%s llm_calls=%s planner=%s template=%s redactions=%s",
        answer.route.value,
        answer.snapshot_id,
        t.get("total_ms"),
        t.get("llm_calls"),
        plan["planner"],
        plan["template"],
        t.get("redactions"),
    )
    return answer


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    with connect(role="app") as conn:
        snapshot = pin_current_snapshot(conn)
        meta = get_snapshot(conn, snapshot)
        docs = conn.execute(
            "SELECT count(*) FROM snapshot_parse_revision WHERE snapshot_id = %s", (snapshot,)
        ).fetchone()
        conn.rollback()
    return {
        "ready": state.deps is not None,
        "snapshot_id": snapshot,
        "snapshot_label": meta.label,
        "documents": docs[0] if docs else 0,
        **state.model_info,
    }


@app.post("/api/ask")
async def ask(req: AskRequest) -> Answer:
    return await _answer_within_limit(req.question)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        yield _sse("status", {"stage": "received", "message": "Searching the index…"})
        try:
            answer = await _answer_within_limit(req.question)
        except HTTPException as exc:
            yield _sse("error", {"message": exc.detail})
            return
        except Exception:
            log.exception("request failed")
            yield _sse("error", {"message": "The request failed. Please retry."})
            return
        yield _sse("status", {"stage": "verified", "route": answer.route.value})
        for section in answer.sections:
            yield _sse("section", section.model_dump())
        yield _sse("citations", [s.model_dump(mode="json") for s in answer.sources])
        yield _sse(
            "done",
            {
                "route": answer.route.value,
                "snapshot_id": answer.snapshot_id,
                "risk_categories": answer.risk_categories,
                "explicit_years": answer.explicit_years,
                "total_ms": answer.trace.get("total_ms"),
                "llm_calls": answer.trace.get("llm_calls"),
                "plan": plan_view(answer.trace),
            },
        )

    return StreamingResponse(events(), media_type="text/event-stream")
