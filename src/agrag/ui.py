"""Web console: run the agent graph, watch every step, compare pipelines, run the evaluation.

Local developer tool (binds to 127.0.0.1, no authentication).
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import __version__
from .config import Settings, build_components
from .evaluation import METRICS, PIPELINES, evaluate, load_questions
from .graph import AgenticRAG, PipelineConfig, RAGState
from .reasoning import Reasoner
from .retrieval.engine import Hit, HybridRetriever

STATIC_DIR = Path(__file__).parent / "ui_static"
MAX_QUESTION_CHARS = 500
MODES = {"bm25", "dense", "hybrid"}


def _hit(hit: Hit, rank: int) -> dict[str, Any]:
    body = hit.chunk.text.split("\n", 1)[-1]
    return {
        "rank": rank,
        "doc_id": hit.doc_id,
        "title": hit.chunk.title,
        "section": hit.chunk.section,
        "text": body,
        "score": round(hit.score, 5),
        "signals": hit.signals,
    }


def _result(state: RAGState, config: PipelineConfig, ms: float) -> dict[str, Any]:
    critique = state.get("critique")
    return {
        "pipeline": config.name,
        "config": {
            "mode": config.mode,
            "mmr": config.use_mmr,
            "router": config.use_router,
            "critic": config.use_critic,
        },
        "answer": state["answer"].text,
        "citations": state["answer"].citations,
        "route": state["decision"].route,
        "attempts": state.get("attempts", 0),
        "critique": critique.model_dump() if critique else None,
        "contexts": [_hit(h, i) for i, h in enumerate(state.get("contexts", []), start=1)],
        "trace": state["trace"],
        "total_ms": round(ms, 1),
    }


class Console:
    """Holds the (expensive) retriever and reasoner; serialises graph runs."""

    def __init__(self, retriever: HybridRetriever, reasoner: Reasoner, settings: Settings) -> None:
        self.retriever = retriever
        self.reasoner = reasoner
        self.settings = settings
        self._lock = threading.Lock()
        self._graphs: dict[PipelineConfig, AgenticRAG] = {}
        self._eval_cache: dict[str, Any] | None = None

    def _rag(self, config: PipelineConfig) -> AgenticRAG:
        if config not in self._graphs:
            self._graphs[config] = AgenticRAG(self.retriever, self.reasoner, config)
        return self._graphs[config]

    def ask(self, question: str, config: PipelineConfig) -> dict[str, Any]:
        with self._lock:
            started = time.perf_counter()
            state = self._rag(config).ask(question)
            return _result(state, config, (time.perf_counter() - started) * 1000)

    def compare(self, question: str) -> list[dict[str, Any]]:
        return [self.ask(question, config) for config in PIPELINES]

    def run_eval(self) -> dict[str, Any]:
        with self._lock:
            if self._eval_cache is None:
                questions = load_questions(self.settings.eval_file)
                started = time.perf_counter()
                scores = evaluate(self.retriever, self.reasoner, questions, PIPELINES)
                kinds = sorted(scores[0].kind_counts)
                self._eval_cache = {
                    "questions": len(questions),
                    "seconds": round(time.perf_counter() - started, 1),
                    "metrics": list(METRICS),
                    "kinds": [{"kind": k, "count": scores[0].kind_counts[k]} for k in kinds],
                    "rows": [
                        {
                            "pipeline": s.name,
                            "overall": {m: round(s.mean(m), 3) for m in METRICS},
                            "by_kind": {
                                k: {
                                    m: round(s.mean(m, k), 3)
                                    for m in ("answer_acc", "full_recall@5")
                                }
                                for k in kinds
                            },
                            "retries": s.retries,
                        }
                        for s in scores
                    ],
                }
            return self._eval_cache


def _config_from(body: dict[str, Any]) -> PipelineConfig:
    base = PipelineConfig(name="custom")
    mode = body.get("mode", base.mode)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    flags = {}
    for key, field in (("mmr", "use_mmr"), ("router", "use_router"), ("critic", "use_critic")):
        if key in body:
            if not isinstance(body[key], bool):
                raise ValueError(f"'{key}' must be true or false")
            flags[field] = body[key]
    return replace(base, mode=mode, **flags)


def _question_from(body: Any) -> str:
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("'question' is required")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"'question' must be at most {MAX_QUESTION_CHARS} characters")
    return question.strip()


async def _json_body(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:
        raise ValueError("body must be valid JSON") from exc


def create_app(
    settings: Settings | None = None,
    *,
    components: tuple[HybridRetriever, Reasoner] | None = None,
) -> Starlette:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        if components is None:
            retriever, reasoner = await run_in_threadpool(build_components, settings)
        else:
            retriever, reasoner = components
        app.state.console = Console(retriever, reasoner, settings)
        yield

    def console(request: Request) -> Console:
        found: Console = request.app.state.console
        return found

    async def index(_: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html")

    async def meta(request: Request) -> Response:
        c = console(request)
        questions = load_questions(settings.eval_file)
        examples = [
            {"question": q.question, "kind": q.kind}
            for q in questions
            if q.id in {"q32", "q37", "q35", "q38", "q10", "q21", "q02", "q05"}
        ]
        docs = sorted({ch.doc_id for ch in c.retriever.chunks})
        return JSONResponse(
            {
                "version": __version__,
                "embedder": c.retriever.embedder.name,
                "reasoner": c.reasoner.name,
                "chunks": len(c.retriever.chunks),
                "docs": docs,
                "examples": examples,
                "pipelines": [p.name for p in PIPELINES],
            }
        )

    async def ask(request: Request) -> Response:
        try:
            body = await _json_body(request)
            question = _question_from(body)
            config = _config_from(body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(await run_in_threadpool(console(request).ask, question, config))

    async def compare(request: Request) -> Response:
        try:
            question = _question_from(await _json_body(request))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(
            {"results": await run_in_threadpool(console(request).compare, question)}
        )

    async def run_eval(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(console(request).run_eval))

    async def doc(request: Request) -> Response:
        doc_id = request.path_params["doc_id"]
        chunks = [ch for ch in console(request).retriever.chunks if ch.doc_id == doc_id]
        if not chunks:
            return JSONResponse({"error": f"unknown document '{doc_id}'"}, status_code=404)
        return JSONResponse(
            {
                "doc_id": doc_id,
                "title": chunks[0].title,
                "sections": [
                    {"section": ch.section, "text": ch.text.split("\n", 1)[-1]} for ch in chunks
                ],
            }
        )

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/meta", meta),
            Route("/api/ask", ask, methods=["POST"]),
            Route("/api/compare", compare, methods=["POST"]),
            Route("/api/eval", run_eval, methods=["POST"]),
            Route("/api/docs/{doc_id:path}", doc),
            Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        ],
        lifespan=lifespan,
    )
