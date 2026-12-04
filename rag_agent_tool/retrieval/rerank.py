"""Reranking opcional; por defecto conserva el orden semántico."""

from __future__ import annotations

from rag_agent_tool.retrieval.retrieve import retrieve


def rerank(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
) -> list[dict]:
    # Implementación base: orden por score de similitud (reranker externo es opcional).
    return retrieve(query, top_k=top_k, source=source)
