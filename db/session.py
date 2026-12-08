"""Inicialización de base de datos y sesiones SQLAlchemy.

Este módulo es el punto de entrada que los tests importan con::
    import db.session as db_session
y pueden monkeypatchear ``session_scope`` y ``init_db`` a través de
``install_fake_session`` de ``tests.fakes``.

La lógica real de motor/fábrica pasó a ``db.engine``, pero este módulo
mantiene compatibilidad con el API antiguo para que los tests y los imports
``from db.session import ...`` sigan funcionando sin cambios.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from db.models import Base, SessionState, utcnow

_ENGINES: dict[str, Engine] = {}
_SESSIONMAKERS: dict[str, sessionmaker[Session]] = {}
_INITIALIZED: set[str] = set()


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
    """Crea la extensión y las tablas una sola vez por URL."""
    url = database_url or get_settings().database_url
    if url in _INITIALIZED:
        return
    engine = get_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    _INITIALIZED.add(url)


@contextmanager
def session_scope(database_url: str | None = None) -> Iterator[Session]:
    """Contexto de sesión: commit en éxito, rollback en excepción, close al final."""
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
    _INITIALIZED.clear()


def session_set(session_id: str, turns: list[dict[str, Any]]) -> None:
    """Guarda o reemplaza los turnos de una sesión (upsert atómico)."""
    init_db()
    state = {"turns": list(turns)}
    with session_scope() as session:
        stmt = (
            insert(SessionState)
            .values(session_id=session_id, state=state)
            .on_conflict_do_update(
                index_elements=["session_id"],
                set_={"state": state, "updated_at": utcnow()},
            )
        )
        session.execute(stmt)


def session_get(session_id: str) -> list[dict[str, Any]] | None:
    """Devuelve los turnos de una sesión, o ``None`` si no existe."""
    init_db()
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
    init_db()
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