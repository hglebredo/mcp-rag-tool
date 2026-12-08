"""Compatibilidad: la caché vive en ``db.cache_repo`` (fuente única).

Este módulo se mantiene como shim para imports existentes.
"""

from db.cache_repo import (  # noqa: F401
    cache_delete,
    cache_get,
    cache_purge,
    cache_set,
    cache_stats,
    delete,
    get,
    invalidate_all,
    purge,
    set,
    stats,
)
from db import init_db, session_scope  # noqa: F401
