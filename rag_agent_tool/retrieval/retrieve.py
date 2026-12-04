"""Recuperación semántica con pgvector, caché y opcional reformulación de consulta."""

from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from config.settings import get_settings
from db.models import CacheEntry, Chunk
from db.session import init_db, session_scope
from rag_agent_tool.observability import metrics as obs
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.utils.llm import chat_completion, embed_texts

logger = get_logger(__name__)


def _cache_key(query: str, top_k: int, source: str | None) -> str:
    payload = f"{query}|{top_k}|{source or ''}"
    return "retrieve:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_get(session, key: str) -> list[dict[str, Any]] | None:
    settings = get_settings()
    if not settings.cache_enabled:
        return None
    row = session.execute(
        select(CacheEntry).where(CacheEntry.key == key)
    ).scalar_one_or_none()
    if row is None:
        return None
    from datetime import datetime, timezone

    if row.expires_at and row.expires_at < datetime.now(timezone.utc):
        session.execute(delete(CacheEntry).where(CacheEntry.key == key))
        return None
    return row.value


def _cache_set(session, key: str, value: list[dict[str, Any]]) -> None:
    settings = get_settings()
    if not settings.cache_enabled:
        return
    from datetime import datetime, timedelta, timezone

    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=settings.cache_ttl_seconds
    )
    stmt = (
        insert(CacheEntry)
        .values(key=key, value=value, expires_at=expires_at)
        .on_conflict_do_update(
            constraint="cache_pkey",
            set_=dict(value=value, expires_at=expires_at),
        )
    )
    session.execute(stmt)


def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    collection: str | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    settings = get_settings()
    coll = collection or settings.collection_name
    k = max(1, min(top_k or settings.default_top_k, settings.max_top_k))
    query_embedding = embed_texts([query])[0]
    distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")

    cache_key = _cache_key(query, k, source)
    cache_status = "bypass" if not use_cache else "miss"
    start = perf_counter()
    try:
        if use_cache:
            init_db()
            with session_scope() as session:
                cached = _cache_get(session, cache_key)
            if cached is not None:
                cache_status = "hit"
                return cached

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
            init_db()
            with session_scope() as session:
                _cache_set(session, cache_key, results)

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

    chunks = retrieve(
        query, top_k=k, source=source, collection=coll, use_cache=False
    )
    reformulated = query
    if not chunks:
        reformulated = _reformulate(query)
        chunks = retrieve(
            reformulated, top_k=k, source=source, collection=coll, use_cache=False
        )

    if use_cache:
        init_db()
        with session_scope() as session:
            cached = _cache_get(session, cache_key)
        if cached is not None:
            return cached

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
        init_db()
        with session_scope() as session:
            _cache_set(session, cache_key, results)

    return results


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

    chunks = retrieve(
        query, top_k=k, source=source, collection=coll, use_cache=False
    )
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
