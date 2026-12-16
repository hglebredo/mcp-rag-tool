"""Fuente única de caché (db.cache_repo): compartida por retrieve y generation.

Sin BD real: se fentan `init_db`/`session_scope` y se inspeccionan las llamadas
de SQLAlchemy para cubrir acceso, expiración, conteo de hits, actualización,
borrado y deshabilitación.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy.dialects.postgresql import dialect

import db.cache_repo as cache_mod
from db.models import CacheEntry
from tests.fakes import FakeResult, FakeSession, install_fake_session


class DelSession(FakeSession):
    """Sesión con ``rowcount=1`` para cubrir el borrado de una entrada."""

    def execute(self, statement):
        self.statements.append(statement)
        return FakeResult(rows=[{}], rowcount=1)


def _row(key, value, hits=0, expires_at=None):
    row = CacheEntry(key=key, value=value, hits=hits, expires_at=expires_at)
    return row


def test_cache_set_then_get_returns_value_and_counts_hits(monkeypatch):
    session = install_fake_session(
        monkeypatch, FakeSession(rows=[_row("k", {"a": 1}, 0)]), cache_mod
    )

    cache_mod.set("k", {"a": 1})
    result = cache_mod.get("k")

    assert result == {"a": 1}
    # Un get devuelve el valor y incrementa los hits de la fila almacenada.
    assert session.rows[0].hits == 1


def test_cache_get_missing_returns_none(monkeypatch):
    _session = install_fake_session(monkeypatch, FakeSession(rows=[]), cache_mod)

    result = cache_mod.get("no-existe")

    assert result is None


def test_cache_get_expires_entry(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="true", RAG_CACHE_TTL_SECONDS="0")

    row = _row("k", {"v": 1}, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
    session = install_fake_session(monkeypatch, FakeSession(rows=[row]), cache_mod)

    # Un expirado se elimina antes de devolver None (no deja basura).
    result = cache_mod.get("k")
    assert result is None

    deletes = [s for s in session.statements if "cache" in str(s) and "DELETE" in str(s)]
    assert len(deletes) == 1


def test_cache_disabled_returns_none_without_db(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="false")

    # Sin BD: get no debería abrir sesión, y set es un no-op.
    result = cache_mod.get("k")
    assert result is None
    cache_mod.set("k", {"a": 1})  # no lanza, es un no-op


def test_cache_set_updates_existing_entry(monkeypatch):
    session = install_fake_session(
        monkeypatch, FakeSession(rows=[_row("k", {"a": 1}, 5)]), cache_mod
    )

    cache_mod.set("k", {"a": 2})

    updates = [s for s in session.statements if "cache" in str(s) and "UPDATE" in str(s)]
    assert len(updates) == 1
    compiled = str(updates[0].compile(dialect=dialect()))
    assert "ON CONFLICT ON CONSTRAINT cache_pkey DO UPDATE" in compiled
    assert "INSERT INTO cache" in compiled
    assert "value = %(param_1)s::JSON" in compiled
    assert "expires_at = %(param_2)s" in compiled


def test_cache_delete_returns_rows_removed(monkeypatch):
    session = install_fake_session(monkeypatch, DelSession(), cache_mod)

    removed = cache_mod.delete("k")

    assert removed == 1
    deletes = [s for s in session.statements if "cache" in str(s) and "DELETE" in str(s)]
    assert len(deletes) == 1


def test_cache_delete_missing_returns_zero(monkeypatch):
    _session = install_fake_session(monkeypatch, FakeSession(), cache_mod)

    removed = cache_mod.delete("no-existe")

    assert removed == 0
