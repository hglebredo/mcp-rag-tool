"""Reranking opcional de fragmentos recuperados.

Cuando `RAG_RERANK_ENABLED=false` (por defecto) conserva el orden semántico
devuelto por `retrieve`. Cuando está activado, usa el LLM como cross-encoder
ligero para re-puntuar y filtrar por `RAG_RERANK_THRESHOLD`.
"""

from __future__ import annotations

from openai import OpenAIError

from config.settings import get_settings
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.utils.llm import chat_completion

_RERANK_PROMPT = (
    "Eres un reranker de fragmentos para búsqueda semántica. "
    "Dada una consulta y un fragmento, devuelve SOLO un número del 0.0 al 1.0 "
    "indicando lo relevante que es el fragmento para responder la consulta. "
    "No añadas texto extra."
)


def _llm_score(query: str, chunk: str) -> float:
    messages = [
        {"role": "system", "content": _RERANK_PROMPT},
        {
            "role": "user",
            "content": f"Consulta: {query}\n\nFragmento: {chunk}\n\nPuntuación:",
        },
    ]
    try:
        text = chat_completion(messages).strip()
        return max(0.0, min(1.0, float(text)))
    except (OpenAIError, ValueError):
        return 0.0


def rerank(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
) -> list[dict]:
    settings = get_settings()
    if not settings.rerank_enabled:
        return retrieve(query, top_k=top_k, source=source)

    chunks = retrieve(query, top_k=settings.rerank_top_k, source=source)
    scored = []
    for chunk in chunks:
        score = _llm_score(query, chunk["content"])
        if score >= settings.rerank_threshold:
            scored.append(
                {
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "content": chunk["content"],
                    "score": round(score, 6),
                    "metadata": chunk["metadata"] or {},
                }
            )

    scored.sort(key=lambda c: c["score"], reverse=True)
    k = top_k or settings.default_top_k
    return scored[:k]
