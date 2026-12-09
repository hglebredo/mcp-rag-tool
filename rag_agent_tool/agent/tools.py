"""Contrato de tools MCP: firmas tipadas y docstrings compartidas con la API REST.

Cada función es la implementación canónica invocada por:
- el servidor MCP stdio (`rag_agent_tool.server`);
- la API REST (`api.app`).
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from config.settings import get_settings
from rag_agent_tool import __version__
from rag_agent_tool.generation.generation import Generator
from rag_agent_tool.ingestion.ingest import reingest
from rag_agent_tool.observability.metrics import track_tool
from rag_agent_tool.retrieval.rerank import rerank
from rag_agent_tool.retrieval.retrieve import retrieve

TopK = Annotated[int | None, Field(default=None, ge=1, le=100)]


@track_tool("rag_retrieve")
def rag_retrieve(query: str, top_k: TopK = None, source: str | None = None) -> dict[str, Any]:
    """Recupera fragmentos semánticamente similares a `query` con su score.

    Args:
        query: Texto de la consulta.
        top_k: Número máximo de fragmentos (usa RAG_DEFAULT_TOP_K si se omite).
        source: Filtra resultados por fuente concreta.

    Returns:
        Lista de fragmentos con `id`, `source`, `content`, `score` y `metadata`.
    """
    return {"query": query, "chunks": retrieve(query, top_k=top_k, source=source)}


@track_tool("rag_rerank")
def rag_rerank(query: str, top_k: TopK = None, source: str | None = None) -> dict[str, Any]:
    """Recupera y reordena fragmentos relevantes para `query`.

    Args:
        query: Texto de la consulta.
        top_k: Número máximo de fragmentos devueltos.
        source: Filtra resultados por fuente concreta.

    Returns:
        Fragmentos reordenados con su score.
    """
    return {"query": query, "chunks": rerank(query, top_k=top_k, source=source)}


@track_tool("rag_answer")
def rag_answer(
    question: str,
    top_k: TopK = None,
    source: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Responde una pregunta de forma determinista citando las fuentes usadas.

    Args:
        question: Pregunta del usuario.
        top_k: Número máximo de fragmentos de contexto.
        source: Filtra el contexto por fuente concreta.
        session_id: Identificador de sesión (preparado para modo agéntico/HITL).

    Returns:
        `answer`, `sources` citadas y `metadata` con modelo, temperatura y chunks.
    """
    result = answer(question, top_k=top_k, source=source)
    result["session_id"] = session_id
    return result


def answer(
    question: str,
    *,
    top_k: TopK = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Seam de generación: tests y API pueden sustituirlo sin tocar la tool."""
    return Generator().answer(question, top_k=top_k, source=source)


@track_tool("rag_converse")
def rag_converse(
    question: str,
    top_k: TopK = None,
    source: str | None = None,
    history: list[dict[str, str]] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Responde en modo conversacional/agéntico multi-turno (retrieve → grade → rewrite).

    Args:
        question: Pregunta actual.
        top_k: Número máximo de fragmentos por paso.
        source: Filtra el contexto por fuente concreta.
        history: Mensajes previos con `role` y `content`.
        session_id: Identificador de sesión para continuar la conversación.

    Returns:
        Respuesta fundamentada, fuentes, historial y metadatos del bucle agéntico.
    """
    from rag_agent_tool.agent.agentic import converse

    return converse(
        question,
        top_k=top_k,
        source=source,
        history=history,
        session_id=session_id,
    )


@track_tool("rag_reingest")
def rag_reingest(source: str | None = None) -> dict[str, Any]:
    """Reindexa una fuente o todas las fuentes de la colección.

    Args:
        source: Ruta/URL de la fuente; si se omite, reindexa todas las fuentes.

    Returns:
        Número de fuentes y fragmentos reindexados.
    """
    return reingest(source=source)


@track_tool("rag_scrape")
def rag_scrape(
    url: str,
    max_depth: int | None = None,
    max_pages: int | None = None,
    save: bool = False,
    ingest: bool = False,
) -> dict[str, Any]:
    """Rastrea URLs en anchura (BFS) desde `url`, con opción de guardar e indexar.

    Args:
        url: URL semilla.
        max_depth: Profundidad máxima de rastreo.
        max_pages: Número máximo de páginas.
        save: Guarda el texto extraído en RAG_SCRAPE_DIR.
        ingest: Indexa las páginas descargadas.

    Returns:
        Páginas visitadas/guardadas/indexadas y estado del rastreo.
    """
    from rag_agent_tool.ingestion.scrape import scrape

    return scrape(url, max_depth=max_depth, max_pages=max_pages, save=save, ingest=ingest)


@track_tool("rag_status")
def rag_status() -> dict[str, Any]:
    """Devuelve el estado del sistema: transporte, BD, tools y configuración activa.

    Returns:
        Diccionario con `status`, `version`, `transport`, `tools`, `database` y `config`.
    """
    settings = get_settings()
    database = _database_status(settings.collection_name)
    return {
        "status": "ok" if database["connected"] else "degraded",
        "version": __version__,
        "transport": settings.mcp_transport,
        "tools": list(TOOL_NAMES),
        "database": database,
        "config": {
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "default_top_k": settings.default_top_k,
            "agentic_enabled": settings.agentic_enabled,
            "cache_enabled": settings.cache_enabled,
        },
    }


def _database_status(collection: str) -> dict[str, Any]:
    from sqlalchemy import text

    from db import get_engine

    try:
        with get_engine().connect() as conn:
            chunks = conn.execute(
                text("SELECT count(*) FROM chunks WHERE collection = :collection"),
                {"collection": collection},
            ).scalar_one()
        return {
            "configured": True,
            "connected": True,
            "collection": collection,
            "chunks": int(chunks),
        }
    except Exception as exc:  # noqa: BLE001 - el estado debe responder siempre
        return {
            "configured": True,
            "connected": False,
            "collection": collection,
            "chunks": None,
            "error": f"{type(exc).__name__}: {exc}",
        }




def graph_retrieve(
    query: str, top_k: TopK = None, method: str = "hybrid"
) -> dict[str, Any]:
    """Recupera entidades y relaciones del grafo de conocimiento Neo4j.

    Args:
        query: Término o pregunta para buscar en el grafo.
        top_k: Número máximo de resultados (usa RAG_DEFAULT_TOP_K si se omite).
        method: ``vector``, ``text2cypher`` o ``hybrid``.

    Returns:
        Entidades del grafo con ``id``, ``label``, ``properties``, ``score`` y ``type``.
    """
    from rag_agent_tool.retrieval.graph_retrieve import graph_retrieve as _graph_retrieve

    return _graph_retrieve(query, top_k=top_k, method=method)


@track_tool("graph_answer")
def graph_answer(
    question: str, top_k: TopK = None, method: str = "hybrid"
) -> dict[str, Any]:
    """Responde una pregunta consultando el grafo de conocimiento Neo4j.

    Combina VectorRetriever y Text2Cypher con un LLM para generar respuestas
    fundamentadas en las relaciones tipadas del grafo.

    Args:
        question: Pregunta del usuario.
        top_k: Número máximo de resultados del grafo.
        method: Método de recuperación (``vector``, ``text2cypher``, ``hybrid``).

    Returns:
        ``answer``, contexto graf, y ``metadata`` con método y modelo.
    """
    from rag_agent_tool.retrieval.graph_retrieve import graph_answer as _graph_answer

    return _graph_answer(question, top_k=top_k, method=method)


@track_tool("graph_converse")
def graph_converse(
    question: str,
    top_k: TopK = None,
    method: str = "hybrid",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Conversación agéntica sobre el grafo de conocimiento.

    Args:
        question: Pregunta actual.
        top_k: Número máximo de resultados del grafo.
        method: Método de recuperación.
        history: Mensajes previos con ``role`` y ``content``.

    Returns:
        Respuesta fundamentada en el grafo, contexto y metadatos.
    """
    from rag_agent_tool.retrieval.graph_retrieve import graph_converse as _graph_converse

    return _graph_converse(question, top_k=top_k, method=method, history=history)


TOOL_NAMES = (
    "rag_retrieve",
    "rag_rerank",
    "rag_answer",
    "rag_converse",
    "rag_reingest",
    "rag_scrape",
    "rag_status",
    # GraphRAG tools
    "graph_retrieve",
    "graph_answer",
    "graph_converse",
)
