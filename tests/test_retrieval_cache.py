"""RetrievalCache: get/set, TTL, invalidación y caché deshabilitada."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import db.cache_repo as cache_mod
from db.models import CacheEntry
from rag_agent_tool.retrieval.cache import RetrievalCache
from tests.fakes import FakeResult, FakeSession, install_fake_session


class DelSession(FakeSession):
    """Sesión con ``rowcount=1`` para cubrir el borrado de una entrada."""

    def execute(self, statement):
        self.statements.append(statement)
        return FakeResult(rows=[{}], rowcount=1)


def _row(key, value, hits=0, expires_at=None):
    row = CacheEntry(key=key, value=value, hits=hits, expires_at=expires_at)
    return row


# ---------------------------------------------------------------------------
# get / set
# ---------------------------------------------------------------------------


def test_retrieval_cache_get_set_returns_value_and_counts_hits(monkeypatch):
    session = install_fake_session(
        monkeypatch, FakeSession(rows=[_row("k", {"a": 1}, 0)]), cache_mod
    )

    cache = RetrievalCache(enabled=True, ttl_seconds=300)
    cache.set("k", {"a": 1})
    result = cache.get("k")

    assert result == {"a": 1}
    assert session.rows[0].hits == 1


def test_retrieval_cache_get_missing_returns_none(monkeypatch):
    install_fake_session(monkeypatch, FakeSession(rows=[]), cache_mod)

    cache = RetrievalCache(enabled=True, ttl_seconds=300)
    assert cache.get("no-existe") is None


def test_retrieval_cache_expires_entry(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="true", RAG_CACHE_TTL_SECONDS="0")

    row = _row(
        "k",
        {"v": 1},
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )
    session = install_fake_session(monkeypatch, FakeSession(rows=[row]), cache_mod)

    cache = RetrievalCache(enabled=True, ttl_seconds=0)
    result = cache.get("k")
    assert result is None

    deletes = [
        s for s in session.statements if "cache" in str(s) and "DELETE" in str(s)
    ]
    assert len(deletes) == 1


def test_retrieval_cache_disabled_returns_none_without_db(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="false")

    cache = RetrievalCache(enabled=False)
    assert cache.get("k") is None
    cache.set("k", {"a": 1})  # no-op, no lanza


# ---------------------------------------------------------------------------
# Invalidación
# ---------------------------------------------------------------------------


def test_retrieval_cache_delete_returns_rows_removed(monkeypatch):
    session = install_fake_session(monkeypatch, DelSession(), cache_mod)

    cache = RetrievalCache(enabled=True, ttl_seconds=300)
    removed = cache.delete("k")

    assert removed == 1
    deletes = [
        s for s in session.statements if "cache" in str(s) and "DELETE" in str(s)
    ]
    assert len(deletes) == 1


def test_retrieval_cache_invalidate_all(monkeypatch):
    captured: dict = {}

    def fake_purge(prefix=None, session=None):
        captured["prefix"] = prefix
        captured["session"] = session
        return 5

    monkeypatch.setattr(cache_mod, "purge", fake_purge)

    cache = RetrievalCache(enabled=True, ttl_seconds=300)
    deleted = cache.invalidate_all()

    assert deleted == 5
    assert captured["prefix"] is None
