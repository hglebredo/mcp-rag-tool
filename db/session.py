"""Inicialización de base de datos y sesiones SQLAlchemy."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from db.models import Base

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
