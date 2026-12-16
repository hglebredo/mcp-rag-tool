"""Capa de acceso a PostgreSQL + pgvector.

Reexporta las interfaces públicas provenientes de los nuevos módulos
específicos por área de responsabilidad:
- ``db.engine`` — motor y fábrica de sesiones.
- ``db.cache_repo`` — repositorio único de caché.
- ``db.session_repo`` — repositorio de sesiones.
"""

from db.cache_repo import (  # noqa: F401
    cache_purge,
    cache_stats,
)
from db.engine import (  # noqa: F401
    get_engine,
    get_sessionmaker,
    init_db,
    reset_db_state,
    session_scope,
)
from db.session_repo import (  # noqa: F401
    session_get,
    session_set,
    session_stats,
)

__all__ = [
    "cache_purge",
    "cache_stats",
    "init_db",
    "session_get",
    "session_scope",
    "session_set",
    "session_stats",
    "get_engine",
    "get_sessionmaker",
    "reset_db_state",
]
