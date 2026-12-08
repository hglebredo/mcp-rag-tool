"""Repositorio único de caché (fuente de verdad para retrieve, generation, ingest y API).

Concentra acceso, expiración, conteo de hits, upsert, invalidación y estadísticas
sobre la tabla ``cache`` para que ninguna otra capa toque ``CacheEntry``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete as sa_delete
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from config.settings import get_settings
from db.models import CacheEntry
from db.engine import init_db, session_scope


def get(key: str) -> dict | None:
    """Devuelve la entrada si existe y no ha expirado.

    Un expirado se elimina antes de devolver ``None`` para no dejar basura.
    """
    settings = get_settings()
    if not settings.cache_enabled:
        return None
    init_db()
    with session_scope() as session:
        row = session.execute(
            select(CacheEntry).where(CacheEntry.key == key)
        ).scalar_one_or_none()
        if row is None:
            return None
        now = datetime.now(timezone.utc)
        if row.expires_at and row.expires_at < now:
            session.execute(sa_delete(CacheEntry).where(CacheEntry.key == key))
            return None
        session.execute(
            update(CacheEntry).where(CacheEntry.key == key).values(hits=CacheEntry.hits + 1)
        )
        return row.value


def set(key: str, value: dict) -> None:
    """Guarda (o actualiza) una entrada con la expiración configurada."""
    settings = get_settings()
    if not settings.cache_enabled:
        return
    init_db()
    with session_scope() as session:
        expires_at = datetime.now(timezone.utc) + timedelta(
            seconds=settings.cache_ttl_seconds
        )
        stmt = (
            insert(CacheEntry)
            .values(key=key, value=value, hits=0, expires_at=expires_at)
            .on_conflict_do_update(
                constraint="cache_pkey",
                set_=dict(value=value, expires_at=expires_at),
            )
        )
        session.execute(stmt)


def delete(key: str) -> int:
    """Elimina una entrada por clave. Devuelve filas eliminadas."""
    settings = get_settings()
    if not settings.cache_enabled:
        return 0
    init_db()
    with session_scope() as session:
        result = session.execute(sa_delete(CacheEntry).where(CacheEntry.key == key))
    return int(result.rowcount or 0)


def invalidate_all(session: Any | None = None) -> int:
    """Invalida toda la caché (p. ej. tras cambios en chunks)."""
    return purge(None, session=session)


def purge(prefix: str | None = None, *, session: Any | None = None) -> int:
    """Borra la caché completa o solo las claves con ``prefix``.

    Args:
        session: Sesión SQLAlchemy existente. Si se pasa, se usa directamente
            (permite invalidar dentro de una transacción abierta).

    Returns:
        Número de filas eliminadas.
    """
    if session is not None:
        stmt = sa_delete(CacheEntry)
        if prefix:
            stmt = stmt.where(CacheEntry.key.like(f"{prefix}%"))
        return int(session.execute(stmt).rowcount or 0)

    init_db()
    with session_scope() as scoped:
        stmt = sa_delete(CacheEntry)
        if prefix:
            stmt = stmt.where(CacheEntry.key.like(f"{prefix}%"))
        result = scoped.execute(stmt)
    return int(result.rowcount or 0)


def stats() -> dict[str, Any]:
    """Estadísticas de la caché: entradas y total de hits."""
    init_db()
    with session_scope() as session:
        total = session.execute(select(func.count()).select_from(CacheEntry)).scalar_one()
        hits = session.execute(
            select(func.coalesce(func.sum(CacheEntry.hits), 0))
        ).scalar_one()
    return {"entries": int(total or 0), "total_hits": int(hits or 0)}


# Alias de compatibilidad.
cache_get = get
cache_set = set
cache_delete = delete
cache_purge = purge
cache_stats = stats
