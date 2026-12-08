"""Dobles compartidos entre los tests: una sola sesión, un solo resultado.

Antes había cinco ``FakeSession`` distintos, tres ``FakeResult``/``_RowsResult``,
un ``FakeChat`` y seis ``fake_scope`` copiados en módulos de test. Aquí conviven
en un único módulo profundo: la variante de ingesta, la de recuperación, la de
caché y la de sesiones/evaluación son modos de la misma clase, seleccionados por
los datos de entrada y por el tipo de sentencia SQLAlchemy recibida.

Los tests solo importan de aquí; ningún doble queda definido en un test.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from db.models import CacheEntry


class FakeResult:
    """Resultado de ``Session.execute``: filas, escalar y ``rowcount``."""

    def __init__(
        self,
        rows: list[Any] | None = None,
        *,
        scalar: Any = None,
        rowcount: int = 0,
    ) -> None:
        self.rows = list(rows or [])
        self._scalar = scalar
        self.rowcount = rowcount

    def all(self) -> list[Any]:
        return self.rows

    def scalars(self) -> FakeResult:
        return self

    def scalar_one(self) -> Any:
        return self._scalar

    def scalar_one_or_none(self) -> Any:
        return self._scalar

    def first(self) -> Any:
        return self.rows[0] if self.rows else None


def _find_source_comparison(node: Any) -> Any:
    """Extrae el valor de ``Chunk.source`` de una expresión where."""
    try:
        from sqlalchemy.sql.elements import BinaryExpression

        if isinstance(node, BinaryExpression):
            left = str(node.left)
            if "source" in left:
                right = node.right
                if hasattr(right, "value"):
                    return right.value
            for child in getattr(node, "clauses", []):
                found = _find_source_comparison(child)
                if found is not None:
                    return found
        elif hasattr(node, "clauses"):
            for child in node.clauses:
                found = _find_source_comparison(child)
                if found is not None:
                    return found
    except Exception:
        pass
    return None


def _extract_source_filter(stmt: Any) -> Any:
    try:
        wc = getattr(stmt, "whereclause", None)
        if wc is None:
            return None
        return _find_source_comparison(wc)
    except Exception:
        return None


def _extract_limit(stmt: Any) -> int | None:
    try:
        lim = getattr(stmt, "_limit", None)
        if lim is not None:
            return int(lim)
    except Exception:
        pass
    return None


class FakeSession:
    """Sesión en memoria con la API que usan los servicios bajo test.

    Modos (se detectan por la sentencia, no por subclases):

    * ingesta: ``add`` y ``execute`` registran objetos y sentencias;
    * recuperación: ``rows`` son chunks y ``distance_by_chunk`` sus distancias;
    * caché: ``rows`` son ``CacheEntry`` y se emulan INSERT/SELECT/UPDATE/DELETE;
    * sesiones/eval: ``scalar``/``has_scalar`` alimentan las consultas escalares
      y ``commit`` asigna ids autoincrementales a los objetos añadidos.
    """

    def __init__(
        self,
        rows: list[Any] | None = None,
        scalar: Any = None,
        has_scalar: bool = False,
        *,
        distance_by_chunk: dict[Any, float] | None = None,
    ) -> None:
        self.statements: list[Any] = []
        self.rows = list(rows or [])
        self.scalar = scalar
        self.has_scalar = has_scalar
        self.distance_by_chunk = distance_by_chunk or {
            getattr(chunk, "id", None): 0.2 for chunk in self.rows
        }
        self.added: list[Any] = []
        self.deleted_keys: list[Any] = []
        self.upserted: list[Any] = []
        self._next_id = 1

    # API de SQLAlchemy usada por los servicios -----------------------------
    def execute(self, statement: Any) -> FakeResult:
        self.statements.append(statement)
        if self.has_scalar:
            return FakeResult(scalar=self.scalar)

        text = str(statement)
        if "chunks" in text and "SELECT" in text:
            return self._select_chunks(statement)
        if "cache" in text and "SELECT" in text:
            return FakeResult(scalar=self._find_cache_row(statement))
        if "cache" in text and "INSERT" in text:
            self._insert_cache_row(statement)
            return FakeResult()
        if "cache" in text and "UPDATE" in text:
            self._bump_hits(statement)
            return FakeResult()
        if "cache" in text and "DELETE" in text:
            self.deleted_keys.append(self._cache_key(statement))
            return FakeResult(rowcount=0)
        return FakeResult(self.rows)

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def commit(self) -> None:
        if not self.added:
            return
        obj = self.added[-1]
        if hasattr(obj, "id") and getattr(obj, "id") is None:
            obj.id = self._next_id
            self._next_id += 1

    def close(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    # Modo recuperación ------------------------------------------------------
    def _select_chunks(self, statement: Any) -> FakeResult:
        rows = list(self.rows)
        source = _extract_source_filter(statement)
        if source is not None:
            rows = [chunk for chunk in rows if getattr(chunk, "source", None) == source]
        limit = _extract_limit(statement)
        if limit is not None:
            rows = rows[:limit]
        return FakeResult(
            [
                (chunk, self.distance_by_chunk.get(getattr(chunk, "id", None), 0.2))
                for chunk in rows
            ]
        )

    # Modo caché -------------------------------------------------------------
    @staticmethod
    def _params(statement: Any) -> dict[str, Any]:
        try:
            return statement.compile().params
        except Exception:
            return {}

    @classmethod
    def _cache_key(cls, statement: Any) -> Any:
        params = cls._params(statement)
        return params.get("key", params.get("key_1"))

    def _find_cache_row(self, statement: Any) -> CacheEntry | None:
        key = self._cache_key(statement)
        for row in self.rows:
            if getattr(row, "key", None) == key:
                return row
        return None

    def _insert_cache_row(self, statement: Any) -> None:
        params = self._params(statement)
        key = params.get("key")
        row = self._find_cache_row(statement)
        if row is None:
            self.rows.append(
                CacheEntry(
                    key=key,
                    value=params.get("value"),
                    hits=int(params.get("hits") or 0),
                    expires_at=params.get("expires_at"),
                )
            )
        else:
            row.value = params.get("value", row.value)
            row.expires_at = params.get("expires_at", row.expires_at)
            self.upserted.append(row)

    def _bump_hits(self, statement: Any) -> None:
        row = self._find_cache_row(statement)
        if row is not None:
            delta = int(self._params(statement).get("hits_1") or 1)
            row.hits = int(getattr(row, "hits", 0) or 0) + delta


class SimpleFakeSession(FakeSession):
    """Alias explícito del modo ingesta, usado por los tests de chunking."""


@contextmanager
def fake_scope(session: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
    """Contextmanager que entrega ``session`` e ignora los argumentos de BD."""
    yield session


def install_fake_session(monkeypatch: Any, session: Any, module: Any) -> Any:
    """Sustituye ``session_scope``/``init_db`` de ``module`` por dobles en memoria."""
    monkeypatch.setattr(
        module, "session_scope", lambda *a, **k: fake_scope(session, *a, **k)
    )
    monkeypatch.setattr(module, "init_db", lambda *a, **k: None)
    return session


def install_fake_sessionmaker(
    monkeypatch: Any, session: Any, module: Any, *noop_names: str
) -> Any:
    """Sustituye el ``get_sessionmaker`` y las DDL de ``module`` por dobles."""
    for name in noop_names:
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    monkeypatch.setattr(module, "get_sessionmaker", lambda *a, **k: lambda: session)
    return session


class FakeChat:
    """Transporte LLM que devuelve respuestas JSON controladas por test.

    Si se pasa ``responses=[...]`` se consumen las respuestas en orden.
    Si no, responde con veredictos constantes (verdict 1 por defecto).
    """

    def __init__(self, *, verdicts: bool = True, responses: list[str] | None = None):
        if responses is not None:
            self._responses = list(responses)
        else:
            self._constant = True
            self._verdict = 1 if verdicts else 0
            self._responses = None

    def __call__(self, prompt: str) -> str:
        if self._responses is not None:
            if not self._responses:
                raise AssertionError("FakeChat: sin respuestas pre-scripteadas")
            return self._responses.pop(0)
        verdicts = ",".join(
            '{"id": %d, "verdict": %d}' % (i + 1, self._verdict) for i in range(3)
        )
        return '{"verdicts": [' + verdicts + "]}"


__all__ = [
    "FakeChat",
    "FakeResult",
    "FakeSession",
    "SimpleFakeSession",
    "fake_scope",
    "install_fake_session",
    "install_fake_sessionmaker",
]
