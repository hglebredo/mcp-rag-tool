"""API REST: contrato de tools, ingesta/scraping y ejecución sobre el mismo código MCP."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from config.settings import get_settings, retrieval_cfg, cache_cfg
from db import session_get, session_stats
from db.cache_repo import purge as cache_purge, stats as cache_stats
from rag_agent_tool import __version__
from rag_agent_tool.agent import agentic, hitl, tools
from rag_agent_tool.agent.agentic import converse, rag_answer_agentic
from rag_agent_tool.ingestion.ingest import ingest
from rag_agent_tool.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_agent_tool.ingestion.scrape import scrape
from rag_agent_tool.observability import (
    new_request_id,
    render_metrics,
    reset_request_id,
    set_request_id,
    setup_async_logging,
)
from rag_agent_tool.observability import metrics as obs
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.retrieval.rerank import rerank
from rag_agent_tool.server import create_server

api_logger = logging.getLogger("rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Usamos app.state.settings para que quede disponible en los endpoints
    # sin necesidad de llamar a get_settings() en cada handler.
    st = get_settings()
    app.state.settings = st
    setup_async_logging(
        level=getattr(logging, st.log_level.upper(), logging.INFO),
        log_file=st.log_file,
        max_bytes=st.log_max_bytes,
        backup_count=st.log_backup_count,
        json_format=(st.log_format.lower() == "json"),
    )
    yield


app = FastAPI(title="MCP RAG Tool", version=__version__, lifespan=lifespan)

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


@app.middleware("http")
async def api_key_auth_middleware(request: Request, call_next: Any) -> Any:
    """Middleware que protege los endpoints con una API key Bearer.

    - Rutas públicas (sin protección): /health, /, /docs, /openapi.json, /redoc, /metrics.
    - Si RAG_API_KEY no está configurada en el entorno, la API queda abierta
      (compatible con desarrollo local).
    - Se espera el header Authorization: Bearer <key>.
    - Si la clave es inválida o falta, devuelve 401.
    """
    # Rutas públicas que no requieren API key
    public_paths = {
        "/health",
        "/",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/metrics",
    }
    if request.url.path in public_paths:
        return await call_next(request)

    # Obtener la API key esperada desde settings
    from config.settings import get_api_key

    expected_key = get_api_key()

    # Si no hay clave configurada, permitir todo (modo desarrollo/local)
    if not expected_key:
        return await call_next(request)

    # Verificar header Authorization: Bearer <key>
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="API key missing or invalid")

    provided_key = auth_header[len("Bearer "):]
    if provided_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid API key")

    return await call_next(request)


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


@contextmanager
def _http_errors() -> Iterator[None]:
    """Traduce excepciones de dominio a respuestas HTTP coherentes."""
    try:
        yield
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
    st = get_settings()  # or: st = retrieval_cfg() if only retrieval fields needed
    return {
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "sources_dir": st.sources_dir,
        "web_enabled": st.allow_web,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Estado del sistema (usado para healthchecks de orquestadores)."""
    return tools.rag_status()


@app.get("/logs")
def logs(lines: int = Query(default=100, ge=1, le=1000)) -> dict[str, Any]:
    """Devuelve las últimas N líneas del archivo de log (si existe).

    Útil para diagnóstico rápido sin acceder al contenedor directamente.
    Si `RAG_LOG_FILE` no está definido o el archivo no existe, devuelve
    una lista vacía.
    """
    settings = get_settings()
    log_file = settings.log_file
    if not log_file:
        return {"file": None, "lines": [], "count": 0}

    path = Path(log_file)
    if not path.exists():
        return {"file": log_file, "lines": [], "count": 0}

    # deque(maxlen=...) itera el archivo en streaming y conserva solo el final.
    with path.open("r", encoding="utf-8", errors="replace") as f:
        lines_to_return = list(deque(f, maxlen=lines))

    parsed: list[Any] = []
    for line in lines_to_return:
        line = line.strip()
        if not line:
            continue
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            parsed.append({"raw": line})

    return {
        "file": log_file,
        "lines": parsed,
        "count": len(parsed),
    }


class SessionRequest(BaseModel):
    """Obtiene una sesión persistente o estadísticas globales."""

    session_id: str | None = None


@app.get("/cache/stats")
def cache_stats_endpoint() -> dict[str, Any]:
    """Estadísticas de la caché de BD (entries, total_hits, enabled, ttl_seconds)."""
    st = get_settings()  # could use cache_cfg() for narrower contract
    stats = cache_stats()
    stats["enabled"] = st.cache_enabled
    stats["ttl_seconds"] = st.cache_ttl_seconds
    return stats


@app.delete("/cache")
def cache_purge_endpoint(
    prefix: str | None = Query(default=None, max_length=64),
) -> dict[str, Any]:
    """Purga la caché completa o las claves con ``prefix``."""
    return {"deleted": cache_purge(prefix), "prefix": prefix}


@app.get("/sessions")
def sessions_list(request: SessionRequest = Depends()):
    """Estadísticas de sesiones persistentes.

    Con ``session_id`` devuelve el historial de esa sesión; sin él,
    estadísticas globales.
    """
    if request.session_id:
        turns = session_get(request.session_id)
        return {
            "session_id": request.session_id,
            "active": turns is not None,
            "turns": turns or [],
        }
    return session_stats()


@app.post("/ingest")
def ingest_source(request: IngestRequest) -> dict[str, Any]:
    with _http_errors():
        return ingest(source=request.source)


@app.post("/scrape")
def scrape_url(request: ScrapeRequest) -> dict[str, Any]:
    with _http_errors():
        return scrape(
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
    kwargs: dict[str, Any] = {
        "question": request.question,
        "top_k": request.top_k,
        "source": request.source,
        "history": request.history,
        "session_id": request.session_id,
    }
    with _http_errors():
        if request.agentic or request.hitl:
            if request.hitl:
                kwargs["hitl"] = request.hitl
            return rag_answer_agentic(**kwargs)
        return converse(**kwargs)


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
    decision = hitl.HumanDecision(
        approved=request.approved,
        note=request.note,
        edited_chunks=request.edited_chunks,
        edited_answer=request.edited_answer,
    )
    with _http_errors():
        return agentic.resume_agentic(pending=request.pending, decision=decision)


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
