"""Motor de base de datos y fábrica de sesiones SQLAlchemy.

Encapsula el ``Engine``, el ``sessionmaker`` y el ciclo de vida
de inicialización/Reset. Cada módulo que necesite una sesión debe
pedirla a través de :func:`get_sessionmaker` o usar
:func:`session_scope` para un contexto transaccional.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from db.models import Base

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
    """Contexto de sesión: hace commit en éxito, rollback en excepción y cierra al final."""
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
    """Dispose de todos los engines y limpia estado global."""
    for engine in _ENGINES.values():
        engine.dispose()
    _ENGINES.clear()
    _SESSIONMAKERS.clear()
    _INITIALIZED.clear()