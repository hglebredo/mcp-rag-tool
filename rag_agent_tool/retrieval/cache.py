"""Caché de recuperación con TTL e invalidación.

``RetrievalCache`` es la abstracción de alto nivel usada por ``retrieve`` y
``Generator``. Por debajo delega en ``db.cache_repo`` (fuente de verdad),
que persiste en la tabla ``cache`` con expiración ``expires_at``.

Cuando la caché está deshabilitada (``RAG_CACHE_ENABLED=false``), ``get``
devuelve siempre ``None`` y ``set`` es un no-op.
"""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from db.cache_repo import delete as repo_delete
from db.cache_repo import get as repo_get
from db.cache_repo import invalidate_all as repo_invalidate_all
from db.cache_repo import purge as repo_purge
from db.cache_repo import set as repo_set


class RetrievalCache:
    def __init__(
        self,
        *,
        enabled: bool | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        settings = get_settings()
        self.enabled = settings.cache_enabled if enabled is None else enabled
        self.ttl_seconds = settings.cache_ttl_seconds if ttl_seconds is None else ttl_seconds

    def get(self, key: str) -> dict | None:
        """Devuelve la entrada si existe y no ha expirado.

        Un expirado se elimina antes de devolver ``None``.
        """
        if not self.enabled:
            return None
        return repo_get(key)

    def set(self, key: str, value: dict) -> None:
        """Guarda (o actualiza) una entrada con la expiración configurada."""
        if not self.enabled:
            return
        repo_set(key, value)

    def delete(self, key: str) -> int:
        """Elimina una entrada por clave. Devuelve filas eliminadas."""
        if not self.enabled:
            return 0
        return repo_delete(key)

    def invalidate_all(self) -> int:
        """Invalida toda la caché (p. ej. tras cambios en chunks)."""
        if not self.enabled:
            return 0
        return repo_invalidate_all()

    def purge(self, prefix: str | None = None) -> int:
        """Borra la caché completa o solo las claves con ``prefix``."""
        if not self.enabled:
            return 0
        return repo_purge(prefix)

    def stats(self) -> dict[str, Any]:
        """Estadísticas de la caché: entradas y total de hits."""
        from db.cache_repo import stats as repo_stats

        return repo_stats()


# Alias de compatibilidad con imports existentes.
cache_get = RetrievalCache().get
cache_set = RetrievalCache().set
cache_delete = RetrievalCache().delete
cache_purge = RetrievalCache().purge
cache_stats = RetrievalCache().stats

__all__ = [
    "RetrievalCache",
    "cache_delete",
    "cache_get",
    "cache_purge",
    "cache_set",
    "cache_stats",
]
