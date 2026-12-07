"""API REST: contrato de tools, ingesta/scraping y ejecución sobre el mismo código MCP."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from config.settings import get_settings
from rag_agent_tool import __version__
from rag_agent_tool.agent import tools
from rag_agent_tool.agent.agentic import converse, rag_answer_agentic
from rag_agent_tool.ingestion.ingest import ingest
from rag_agent_tool.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_agent_tool.ingestion.scrape import scrape
from rag_agent_tool.observability import (
    new_request_id,
    render_metrics,
    reset_request_id,
    set_request_id,
    setup_logging,
)
from rag_agent_tool.observability import metrics as obs
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.retrieval.rerank import rerank
from rag_agent_tool.server import create_server

setup_logging()
api_logger = logging.getLogger("rag.api")

app = FastAPI(title="MCP RAG Tool", version=__version__)

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: getattr(tools, name) for name in tools.TOOL_NAMES
}


@app.middleware("http")
async def observability_middleware(request: Request, call_next: Any) -> Any:
    """Asigna request-id, registra la traza estructurada y mide la latencia."""

    request_id = request.headers.get("x-request-id") or new_request_id()
    token = set_request_id(request_id)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration = time.perf_counter() - start
        route = request.scope.get("route")
        # Ruta normalizada para evitar explosión de cardinalidad en 404/sondas.
        route_path = getattr(route, "path", None) or "<unmatched>"
        obs.HTTP_REQUESTS.labels(
            method=request.method, path=route_path, status=str(status)
        ).inc()
        obs.HTTP_LATENCY.labels(method=request.method, path=route_path).observe(
            duration
        )
        level = logging.WARNING if status >= 500 else logging.INFO
        api_logger.log(
            level,
            "http_request",
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "route": route_path,
                "status": status,
                "duration_ms": round(duration * 1000, 2),
            },
        )
        reset_request_id(token)


class InvokeRequest(BaseModel):
    arguments: dict[str, Any] = {}


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1)


class ScrapeRequest(BaseModel):
    url: str = Field(..., min_length=1)
    max_depth: int | None = Field(default=None, ge=0)
    max_pages: int | None = Field(default=None, ge=0)
    save: bool = False
    ingest: bool = False


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = None
    rerank: bool = False


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = None
    history: list[dict[str, str]] | None = None
    session_id: str | None = None
    agentic: bool = False
    hitl: bool = False


def _run(fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    try:
        return fn(**kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (IsADirectoryError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/tools")
async def list_tools() -> list[dict[str, Any]]:
    registered = await create_server().list_tools()
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
        }
        for tool in registered
    ]


@app.get("/status")
async def status() -> dict[str, Any]:
    return tools.rag_status()


@app.get("/sources")
def sources() -> dict[str, Any]:
    """Formatos soportados y directorio de fuentes (usado para diagnóstico/observabilidad)."""
    return {
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "sources_dir": get_settings().sources_dir,
        "web_enabled": get_settings().allow_web,
    }


@app.post("/ingest")
def ingest_source(request: IngestRequest) -> dict[str, Any]:
    return _run(ingest, source=request.source)


@app.post("/scrape")
def scrape_url(request: ScrapeRequest) -> dict[str, Any]:
    return _run(
        scrape,
        url=request.url,
        max_depth=request.max_depth,
        max_pages=request.max_pages,
        save=request.save,
        ingest=request.ingest,
    )


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest) -> dict[str, Any]:
    if request.rerank:
        chunks = rerank(request.query, top_k=request.top_k, source=request.source)
    else:
        chunks = retrieve(request.query, top_k=request.top_k, source=request.source)
    return {"query": request.query, "chunks": chunks}


@app.post("/answer")
def answer_endpoint(request: AnswerRequest) -> dict[str, Any]:
    fn = rag_answer_agentic if (request.agentic or request.hitl) else converse
    kwargs: dict[str, Any] = {
        "question": request.question,
        "top_k": request.top_k,
        "source": request.source,
        "history": request.history,
        "session_id": request.session_id,
    }
    if fn is rag_answer_agentic and request.hitl:
        kwargs["hitl"] = request.hitl
    return _run(fn, **kwargs)


class ResumeRequest(BaseModel):
    """Reanuda una acción pausada por HITL con la decisión humana."""

    pending: dict[str, Any]
    approved: bool
    note: str = ""
    edited_chunks: list[dict[str, Any]] | None = None
    edited_answer: str | None = None


@app.post("/answer/resume")
def answer_resume(request: ResumeRequest) -> dict[str, Any]:
    """Reanuda tras aprobación/rechazo humano (human-in-the-loop)."""
    from rag_agent_tool.agent.agentic import resume_agentic
    from rag_agent_tool.agent.hitl import HumanDecision

    decision = HumanDecision(
        approved=request.approved,
        note=request.note,
        edited_chunks=request.edited_chunks,
        edited_answer=request.edited_answer,
    )
    return _run(resume_agentic, pending=request.pending, decision=decision)


class EvaluateRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = None
    agentic: bool = False


@app.post("/evaluate")
def evaluate_endpoint(request: EvaluateRequest) -> dict[str, Any]:
    """Ejecuta RAG sobre una pregunta y devuelve métricas (LLM-as-judge)."""
    from rag_agent_tool.evaluation.metrics import evaluate_question

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question no puede estar vacía")
    try:
        result = evaluate_question(
            request.question, top_k=request.top_k, source=request.source
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "question": request.question,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "metrics": result.get("metrics", {}),
    }


@app.post("/tools/{name}/invoke")
async def invoke(name: str, request: InvokeRequest) -> dict[str, Any]:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        raise HTTPException(status_code=404, detail=f"Unknown tool: {name}")
    try:
        return fn(**request.arguments)
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/metrics")
def metrics_endpoint() -> PlainTextResponse:
    """Métricas del sistema en formato Prometheus (text/plain; version=0.0.4)."""

    if not get_settings().metrics_enabled:
        raise HTTPException(
            status_code=404, detail="metrics deshabilitadas (RAG_METRICS_ENABLED=false)"
        )
    return PlainTextResponse(render_metrics(), media_type="text/plain; version=0.0.4")
