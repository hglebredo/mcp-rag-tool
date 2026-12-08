"""Recuperación semántica con pgvector y caché de respuestas compartida.

La lógica de caché (acceso, expiración, conteo de hits) vive en
``rag_agent_tool.retrieval.cache`` para que ``retrieve`` y ``Generator`` la
reutilicen con una única implementación. ``_cache_key`` se mantiene aquí porque
es parte del contrato de la recuperación.
"""

from __future__ import annotations

import hashlib
from time import perf_counter
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert

from config.settings import get_settings, retrieval_cfg
from db.models import Chunk
from db import init_db, session_scope
from db.cache_repo import get as cache_get, set as cache_set
from rag_agent_tool.observability import metrics as obs
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.utils.llm import chat_completion, embed_texts

logger = get_logger(__name__)


def _cache_key(
    query: str,
    top_k: int,
    source: str | None,
    *,
    collection: str | None = None,
    embedding_model: str | None = None,
    min_score: float | None = None,
) -> str:
    """Clave con cada parámetro que cambia el resultado de ``retrieve``.

    La clave se calcula *sin* embedding: el modelo identifica el espacio
    vectorial, así que un hit de caché no paga una llamada de embedding.
    """
    payload = (
        f"{query}|{top_k}|{source or ''}|{collection or ''}|"
        f"{embedding_model or ''}|{min_score or 0.0}"
    )
    return "retrieve:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    collection: str | None = None,
    use_cache: bool = True,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    coll = collection or settings.collection_name
    k = max(1, min(top_k or settings.default_top_k, settings.max_top_k))

    cache_status = "bypass" if not use_cache else "miss"
    query_embedding: list[float] | None = None
    start = perf_counter()
    try:
        cache_key = _cache_key(
            query,
            k,
            source,
            collection=coll,
            embedding_model=settings.embedding_model,
            min_score=settings.min_score,
        )
        if use_cache:
            cached = cache_get(cache_key)
            if cached is not None:
                cache_status = "hit"
                logger.debug("retrieve cache hit")
                return cached

        logger.debug("proceeding to embed path")
        # Un hit de caché ya no paga una llamada de embedding: solo se embede
        # cuando hay que hacer la consulta real.
        query_embedding = embed_texts([query])[0]
        distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")

        init_db()
        with session_scope() as session:
            stmt = (
                select(Chunk, distance)
                .where(Chunk.collection == coll)
                .order_by(distance.asc())
                .limit(k)
            )
            if source:
                stmt = stmt.where(Chunk.source == source)
            rows = session.execute(stmt).all()

        results: list[dict[str, Any]] = []
        for chunk, dist in rows:
            score = 1.0 - float(dist)
            if score < settings.min_score:
                continue
            results.append(
                {
                    "id": chunk.id,
                    "source": chunk.source,
                    "content": chunk.content,
                    "score": round(score, 6),
                    "metadata": chunk.metadata_ or {},
                }
            )

        if use_cache:
            cache_set(cache_key, results)

        return results
    finally:
        duration = perf_counter() - start
        obs.RETRIEVALS.labels(cache=cache_status).inc()
        obs.RETRIEVAL_LATENCY.observe(duration)
        logger.debug(
            "retrieve",
            extra={
                "event": "retrieve",
                "cache": cache_status,
                "duration_ms": round(duration * 1000, 2),
            },
        )


def semantic_search(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    collection: str | None = None,
) -> dict[str, Any]:
    """Recupera chunks relevantes; si no hay resultados, reformula con LLM y reintenta.

    Returns:
        dict con `found`, `chunks`, `reformulated` (consulta original o reformulada).
    """
    settings = get_settings()
    coll = collection or settings.collection_name
    k = max(1, min(top_k or settings.default_top_k, settings.max_top_k))

    chunks = retrieve(query, top_k=k, source=source, collection=coll, use_cache=False)
    reformulated = query
    if not chunks:
        reformulated = _reformulate(query)
        chunks = retrieve(
            reformulated, top_k=k, source=source, collection=coll, use_cache=False
        )

    return {
        "found": len(chunks) > 0,
        "chunks": chunks,
        "reformulated": reformulated,
        "query": query,
    }


def _reformulate(query: str) -> str:
    """Reescribe la consulta para mejorar la recuperación semántica."""
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente que reescribe preguntas de usuarios para "
                "mejorar la búsqueda semántica en una base de conocimientos. "
                "Devuelve SOLO la pregunta reescrita, sin comillas ni explicaciones."
            ),
        },
        {"role": "user", "content": query},
    ]
    return chat_completion(messages).strip() or query
