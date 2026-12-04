"""Recuperación semántica con pgvector."""

from __future__ import annotations

from sqlalchemy import select

from config.settings import get_settings
from db.models import Chunk
from db.session import init_db, session_scope
from rag_agent_tool.utils.llm import embed_texts


def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    collection: str | None = None,
) -> list[dict]:
    settings = get_settings()
    coll = collection or settings.collection_name
    k = max(1, min(top_k or settings.default_top_k, settings.max_top_k))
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

    results: list[dict] = []
    for chunk, dist in rows:
        score = 1.0 - float(dist)
        results.append(
            {
                "id": chunk.id,
                "source": chunk.source,
                "content": chunk.content,
                "score": round(score, 6),
                "metadata": chunk.metadata_ or {},
            }
        )
    return results
