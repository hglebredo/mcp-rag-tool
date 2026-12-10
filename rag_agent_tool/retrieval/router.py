"""Enrutador de recuperación: elige la vía más eficiente (semántica o grafo).

Ofrece :func:`retrieve_best`, que intenta primero la recuperación basada en
grafo (Neo4j/GraphRAG) cuando está configurada y disponible, y cae en la
recuperación semántica (pgvector) como fallback. También puede forzar una vía
con el parámetro ``prefer``.

La decisión se basa en:
* ``prefer="graph"``: fuerza GraphRAG.
* ``prefer="semantic"``: fuerza pgvector.
* ``prefer="auto"`` (por defecto): intenta GraphRAG si las dependencias del
  grafo están instaladas; si falla (neo4j no disponible, error de conexión,
  etc.) hace fallback a semántica.
"""

from __future__ import annotations

from typing import Any

from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.retrieve import retrieve

logger = get_logger(__name__)


def _graph_available() -> bool:
    """Devuelve True si las dependencias de Neo4j/GraphRAG se pueden importar."""
    try:
        import neo4j  # noqa: F401 - solo se verifica disponibilidad
        import neo4j_graphrag  # noqa: F401 - idem
    except ImportError:
        return False
    return True


def retrieve_best(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    collection: str | None = None,
    use_cache: bool = True,
    prefer: str = "auto",
) -> dict[str, Any]:
    """Recupera contexto usando la vía más eficiente disponible.

    Args:
        query: Consulta del usuario.
        top_k: Número máximo de resultados.
        source: Filtro por fuente (solo semántica).
        collection: Colección vectorial (solo semántica).
        use_cache: Usar caché de recuperación (solo semántica).
        prefer: ``"auto"`` (intenta grafo, fallback semántica),
            ``"graph"`` (fuerza GraphRAG) o ``"semantic"`` (fuerza pgvector).

    Returns:
        Dict con ``results`` (lista de fragmentos/entidades), ``method``
        (``"semantic"``, ``"graph_vector"``, ``"graph_text2cypher"`` o
        ``"graph_hybrid"``) y ``source`` (``"pgvector"`` o ``"neo4j"``).
    """
    if prefer == "semantic":
        results = retrieve(
            query,
            top_k=top_k,
            source=source,
            collection=collection,
            use_cache=use_cache,
        )
        return {
            "results": results,
            "method": "semantic",
            "source": "pgvector",
            "query": query,
        }

    if prefer == "graph":
        if not _graph_available():
            raise RuntimeError("GraphRAG solicitado pero neo4j_graphrag no está instalado")
        return _via_graph(query, top_k=top_k)

    # auto: intenta grafo si está disponible, fallback a semántica.
    if _graph_available():
        try:
            return _via_graph(query, top_k=top_k)
        except Exception as exc:  # noqa: BLE001 - fallback ante cualquier fallo del grafo
            logger.debug(
                "graph retrieve falló, fallback a semántica",
                extra={"event": "retrieve_fallback", "reason": str(exc)},
            )

    results = retrieve(
        query,
        top_k=top_k,
        source=source,
        collection=collection,
        use_cache=use_cache,
    )
    return {
        "results": results,
        "method": "semantic",
        "source": "pgvector",
        "query": query,
    }


def _via_graph(query: str, *, top_k: int | None = None) -> dict[str, Any]:
    from rag_agent_tool.retrieval.graph_retrieve import graph_retrieve

    result = graph_retrieve(query, top_k=top_k, method="hybrid")
    method = result.get("method", "hybrid")
    return {
        "results": result.get("vector_results", []) + result.get("cypher_results", []),
        "method": f"graph_{method}",
        "source": "neo4j",
        "query": query,
        "cypher_query": result.get("cypher_query"),
    }
