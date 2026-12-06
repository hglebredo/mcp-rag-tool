"""Inicialización de base de datos y sesiones SQLAlchemy."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from db.models import Base, CacheEntry, SessionState

_ENGINES: dict[str, Engine] = {}
_SESSIONMAKERS: dict[str, sessionmaker[Session]] = {}


def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    if url not in _ENGINES:
        connect_args = {"connect_timeout": 2} if url.startswith("postgresql") else {}
        _ENGINES[url] = create_engine(
            url, pool_pre_ping=True, future=True, connect_args=connect_args
        )
    return _ENGINES[url]


def get_sessionmaker(database_url: str | None = None) -> sessionmaker[Session]:
    url = database_url or get_settings().database_url
    if url not in _SESSIONMAKERS:
        _SESSIONMAKERS[url] = sessionmaker(
            bind=get_engine(url), autoflush=False, autocommit=False, future=True
        )
    return _SESSIONMAKERS[url]


def init_db(database_url: str | None = None) -> None:
    engine = get_engine(database_url)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(database_url: str | None = None) -> Iterator[Session]:
    session = get_sessionmaker(database_url)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_db_state() -> None:
    for engine in _ENGINES.values():
        engine.dispose()
    _ENGINES.clear()
    _SESSIONMAKERS.clear()


def cache_stats() -> dict[str, Any]:
    """Estadísticas de la caché: entradas y total de hits."""
    with session_scope() as session:
        total = session.execute(
            select(func.count()).select_from(CacheEntry)
        ).scalar_one()
        hits = session.execute(
            select(func.coalesce(func.sum(CacheEntry.hits), 0))
        ).scalar_one()
    return {"entries": int(total or 0), "total_hits": int(hits or 0)}


def session_get(session_id: str) -> list[dict[str, Any]] | None:
    """Devuelve los turnos de una sesión, o ``None`` si no existe."""
    with session_scope() as session:
        row = session.execute(
            select(SessionState).where(SessionState.session_id == session_id)
        ).scalar_one_or_none()
        if row is None:
            return None
        state = row.state if isinstance(row.state, dict) else {}
    return list(state.get("turns", []))


def session_stats() -> dict[str, Any]:
    """Estadísticas globales de sesiones: activas y turnos totales."""
    with session_scope() as session:
        total = session.execute(
            select(func.count()).select_from(SessionState)
        ).scalar_one()
        rows = session.execute(select(SessionState)).scalars().all()
        total_turns = sum(
            len(row.state.get("turns", [])) if isinstance(row.state, dict) else 0
            for row in rows
        )
    return {"active_sessions": int(total or 0), "total_turns": int(total_turns)}
