"""Pipeline de ingesta: cargar, chunkear, embedder, guardar en pgvector."""

from __future__ import annotations

from sqlalchemy import delete

from config.settings import get_settings
from db.models import Chunk
from db.session import init_db, session_scope
from rag_agent_tool.ingestion.chunking import chunk_text
from rag_agent_tool.ingestion.loaders import load_source
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.utils.llm import embed_texts

logger = get_logger(__name__)


def ingest_text(text: str, source: str, *, collection: str | None = None) -> dict:
    settings = get_settings()
    coll = collection or settings.collection_name
    chunks = chunk_text(
        text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        return {"source": source, "collection": coll, "chunks": 0, "status": "empty"}

    embeddings = embed_texts(chunks)
    init_db()
    with session_scope() as session:
        session.execute(
            delete(Chunk).where(Chunk.collection == coll, Chunk.source == source)
        )
        for content, embedding in zip(chunks, embeddings, strict=True):
            session.add(
                Chunk(
                    collection=coll,
                    source=source,
                    content=content,
                    embedding=embedding,
                    metadata_={"source": source},
                )
            )
    logger.info("ingest.completed", extra={"source": source, "chunks": len(chunks)})
    return {"source": source, "collection": coll, "chunks": len(chunks), "status": "ok"}


def ingest_source(source: str, *, collection: str | None = None) -> dict:
    return ingest_text(load_source(source), source, collection=collection)


def reingest(*, source: str | None = None, collection: str | None = None) -> dict:
    settings = get_settings()
    coll = collection or settings.collection_name
    if source:
        return ingest_source(source, collection=coll)

    init_db()
    with session_scope() as session:
        sources = [
            row[0]
            for row in session.query(Chunk.source)
            .filter(Chunk.collection == coll)
            .distinct()
            .all()
        ]
    if not sources:
        return {"collection": coll, "sources": 0, "chunks": 0, "status": "empty"}
    results = [ingest_source(src, collection=coll) for src in sources]
    return {
        "collection": coll,
        "sources": len(results),
        "chunks": sum(r.get("chunks", 0) for r in results),
        "status": "ok",
        "details": results,
    }
