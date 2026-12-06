"""Pipeline de ingesta: cargar, preprocesar, deduplicar, trocear, embedder y guardar."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func

from config.settings import get_settings
from db.models import CacheEntry, Chunk
from db.session import init_db, session_scope
from rag_agent_tool.ingestion.chunking import chunk_text
from rag_agent_tool.ingestion.dedup import dedup_chunks
from rag_agent_tool.ingestion.embeddings import embed_chunks
from rag_agent_tool.ingestion.loaders import (
    is_url,
    list_source_files,
    load_source,
    resolve_source_path,
    source_format,
)
from rag_agent_tool.ingestion.preprocessing import preprocess_text
from rag_agent_tool.observability.logging import get_logger

logger = get_logger(__name__)


def _invalidate_cache(session) -> None:
    """Invalida solo las entradas de caché cuya TTL ya venció.

    En lugar de un ``DELETE * FROM cache`` (que vaciaba toda la caché en
    cada ingesta y penalizaba las lecturas durante ingesta masiva), se
    eliminan únicamente las filas expiradas, usando el índice sobre
    ``CacheEntry.expires_at``. Las entradas dentro del TTL se conservan.
    """
    session.execute(delete(CacheEntry).where(CacheEntry.expires_at < func.now()))


def ingest_text(
    text: str,
    source: str,
    *,
    collection: str | None = None,
    format: str = "text",
) -> dict[str, Any]:
    """Indexa texto plano de forma idempotente (reemplaza chunks y limpia caché)."""
    settings = get_settings()
    coll = collection or settings.collection_name
    cleaned = preprocess_text(text)
    chunks = dedup_chunks(
        chunk_text(
            cleaned,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    )
    embeddings = embed_chunks(chunks)

    init_db()
    with session_scope() as session:
        session.execute(
            delete(Chunk).where(Chunk.collection == coll, Chunk.source == source)
        )
        _invalidate_cache(session)
        for index, (content, embedding) in enumerate(
            zip(chunks, embeddings, strict=True)
        ):
            session.add(
                Chunk(
                    collection=coll,
                    source=source,
                    content=content,
                    embedding=embedding,
                    metadata_={
                        "source": source,
                        "format": format,
                        "chunk_index": index,
                        "chunks": len(chunks),
                    },
                )
            )

    status = "ok" if chunks else "empty"
    logger.info(
        "ingest.completed",
        extra={
            "source": source,
            "collection": coll,
            "format": format,
            "chunks": len(chunks),
            "status": status,
        },
    )
    return {
        "source": source,
        "collection": coll,
        "format": format,
        "chunks": len(chunks),
        "status": status,
    }


def ingest_source(source: str, *, collection: str | None = None) -> dict[str, Any]:
    """Carga una fuente (archivo o URL) y la indexa."""
    if is_url(source):
        text = load_source(source)
    else:
        path = resolve_source_path(source)
        if path.is_dir():
            return ingest_directory(path, collection=collection)
        text = load_source(str(path))
    return ingest_text(
        text,
        source,
        collection=collection,
        format=source_format(source),
    )


def ingest(source: str, *, collection: str | None = None) -> dict[str, Any]:
    """Punto de entrada único: archivo, URL o directorio."""
    return ingest_source(source, collection=collection)


def ingest_directory(
    directory: str | Path | None = None,
    *,
    collection: str | None = None,
) -> dict[str, Any]:
    """Indexa todos los archivos soportados de un directorio, sin abortar el lote."""
    settings = get_settings()
    coll = collection or settings.collection_name
    root = Path(directory or settings.sources_dir).expanduser()
    files = list_source_files(root)

    details: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in files:
        try:
            details.append(ingest_source(str(path), collection=coll))
        except Exception as exc:  # noqa: BLE001 - una fuente no debe abortar el lote
            logger.warning(
                "ingest.source_failed",
                extra={"source": str(path), "error": f"{type(exc).__name__}: {exc}"},
            )
            errors.append(
                {"source": str(path), "error": f"{type(exc).__name__}: {exc}"}
            )

    if not files:
        status = "empty"
    elif errors:
        status = "partial"
    else:
        status = "ok"
    return {
        "directory": str(root),
        "collection": coll,
        "sources": len(details),
        "chunks": sum(item.get("chunks", 0) for item in details),
        "status": status,
        "errors": errors,
        "details": details,
    }


def reingest(
    *,
    source: str | None = None,
    collection: str | None = None,
) -> dict[str, Any]:
    """Reindexa una fuente concreta o todas las fuentes ya almacenadas."""
    settings = get_settings()
    coll = collection or settings.collection_name
    if source:
        return ingest(source, collection=coll)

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
        sources_dir = Path(settings.sources_dir).expanduser()
        if sources_dir.is_dir():
            return ingest_directory(sources_dir, collection=coll)
        return {
            "collection": coll,
            "sources": 0,
            "chunks": 0,
            "status": "empty",
            "errors": [],
            "details": [],
        }

    details: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for stored_source in sources:
        try:
            details.append(ingest(stored_source, collection=coll))
        except Exception as exc:  # noqa: BLE001 - reindexar una fuente no debe abortar el resto
            logger.warning(
                "reingest.source_failed",
                extra={
                    "source": stored_source,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            errors.append(
                {"source": stored_source, "error": f"{type(exc).__name__}: {exc}"}
            )

    return {
        "collection": coll,
        "sources": len(details),
        "chunks": sum(item.get("chunks", 0) for item in details),
        "status": "partial" if errors else "ok",
        "errors": errors,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: `python -m rag_agent_tool.ingestion.ingest [source] [--reingest]`."""
    from rag_agent_tool.observability.logging import setup_logging

    setup_logging()

    parser = argparse.ArgumentParser(description="Ingesta de fuentes en pgvector")
    parser.add_argument("source", nargs="?", help="Archivo o URL a indexar")
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Reindexa todas las fuentes ya almacenadas",
    )
    parser.add_argument("--collection", default=None, help="Colección lógica")
    args = parser.parse_args(argv)

    try:
        if args.source:
            result = ingest(args.source, collection=args.collection)
        elif args.reingest:
            result = reingest(collection=args.collection)
        else:
            result = ingest_directory(collection=args.collection)
    except (FileNotFoundError, PermissionError, IsADirectoryError, ValueError) as exc:
        print(
            json.dumps(
                {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
