"""Reranking opcional de fragmentos recuperados.

Cuando `RAG_RERANK_ENABLED=false` (por defecto) conserva el orden semántico
devuelto por `retrieve`. Cuando está activado, usa el LLM como cross-encoder
ligero para re-puntuar y filtrar por `RAG_RERANK_THRESHOLD`. Todos los
fragmentos se puntúan en una única llamada al LLM (batch) para reducir
latencia y coste respecto a una llamada por fragmento (O(n) → O(1)).
"""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.utils.llm import chat_completion, chat_json

_BATCH_INSTRUCTION = (
    "Puntúa cada fragmento de la lista para la consulta. Devuelve SOLO un "
    'objeto JSON con forma {"scores": [v1, ..., vN]}; vi es la puntuación '
    "entre 0.0 y 1.0 de relevancia del fragmento i. No añadas texto extra."
)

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
    except Exception:
        return 0.0


def _batch_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    parts = [_BATCH_INSTRUCTION, f"Consulta: {query}", "Fragmentos:"]
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"{i}. {chunk.get('content', '')}")
    return "\n".join(parts)


def _llm_scores(query: str, chunks: list[dict[str, Any]]) -> list[float]:
    """Puntúa todos los fragmentos con una única llamada al LLM (batch).

    Si la llamada batch no produce un JSON válido o con el número de
    puntuaciones esperado, se degrada al fallback de una llamada por
    fragmento (``_llm_score``).
    """
    if not chunks:
        return []
    prompt = _batch_prompt(query, chunks)
    try:
        payload = chat_json(prompt, model=get_settings().rerank_model)
        scores = payload.get("scores") if isinstance(payload, dict) else None
        if isinstance(scores, list) and len(scores) == len(chunks):
            return [max(0.0, min(1.0, float(s))) for s in scores]
    except Exception:  # noqa: BLE001 - fallback por fragmento
        pass
    return [_llm_score(query, chunk["content"]) for chunk in chunks]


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
    if not chunks:
        return []

    scores = _llm_scores(query, chunks)
    scored = []
    for chunk, score in zip(chunks, scores, strict=True):
        if score >= settings.rerank_threshold:
            chunk["score"] = round(score, 6)
            scored.append(chunk)

    scored.sort(key=lambda c: c["score"], reverse=True)
    k = top_k or settings.default_top_k
    return scored[:k]
