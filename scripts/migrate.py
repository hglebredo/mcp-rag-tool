"""Migración idempotante del esquema.

Aplica (solo si no existen) las tablas base (`chunks`, `cache`, `sessions`),
la tabla de evaluación `rag_eval_runs` y el índice sobre
`CacheEntry.expires_at`. La migración es no destructiva: no altera datos
existentes y puede ejecutarse repetidamente.

Uso:
    python -m scripts.migrate
"""

from __future__ import annotations

from sqlalchemy import Index

from db.models import Base, CacheEntry
from db.session import get_engine
from rag_agent_tool.evaluation.store import RagEvalRun


def migrate() -> None:
    """Crea las tablas e índices que falten, sin tocar los datos."""
    engine = get_engine()
    # Tablas base (chunks, cache, sessions) si la BD todavía no existe.
    Base.metadata.create_all(engine)
    # Tabla de evaluación (rag_eval_runs), idempotente.
    RagEvalRun.__table__.create(engine, checkfirst=True)
    # Índice sobre CacheEntry.expires_at (TTL) si la tabla ya existía.
    Index("ix_cache_expires_at", CacheEntry.__table__.c.expires_at).create(
        engine, checkfirst=True
    )


if __name__ == "__main__":
    migrate()
