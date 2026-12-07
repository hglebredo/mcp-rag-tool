"""FEAT004 / US004: recuperación semántica con pgvector, caché, min_score y rerank.

Prueba retrieve (top_k, filtro por source, min_score, caché), semantic_search
(reformulación cuando no hay resultados) y rerank opcional. Sin BD ni LLM reales.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from rag_agent_tool.retrieval import retrieve as retrieval_mod
from rag_agent_tool.retrieval.retrieve import retrieve, semantic_search
from rag_agent_tool.retrieval.rerank import rerank


class FakeChunk:
    def __init__(self, id_, source, content, metadata=None, embedding=None):
        self.id = id_
        self.source = source
        self.content = content
        self.metadata_ = metadata or {}
        self.embedding = embedding or [0.1, 0.0]


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows

    def scalar_one_or_none(self):
        return None


def _find_source_comparison(node):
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


def _extract_source_filter(stmt):
    try:
        wc = getattr(stmt, "whereclause", None)
        if wc is None:
            return None
        return _find_source_comparison(wc)
    except Exception:
        return None


def _extract_limit(stmt):
    try:
        lim = getattr(stmt, "_limit", None)
        if lim is not None:
            return int(lim)
    except Exception:
        pass
    return None


class FakeSession:
    def __init__(self, chunks, distance_by_chunk=None):
        self.chunks = chunks
        self.distance_by_chunk = distance_by_chunk or {c.id: 0.2 for c in chunks}
        self.statements = []
        self.added = []
        self.deleted_keys = []
        self.upserted = []

    def execute(self, statement):
        self.statements.append(str(statement))
        text = str(statement)
        if "cache" in text and "SELECT" in text:
            return FakeResult([])
        if "chunks" in text and "SELECT" in text:
            rows = list(self.chunks)
            source_filter = _extract_source_filter(statement)
            if source_filter is not None:
                rows = [c for c in rows if c.source == source_filter]
            limit = _extract_limit(statement)
            if limit is not None:
                rows = rows[:limit]
            return FakeResult([(c, self.distance_by_chunk.get(c.id, 0.2)) for c in rows])
        return FakeResult([])

    def add(self, obj):
        self.added.append(obj)


def _patch(monkeypatch, session, embeddings=None):
    embeddings = embeddings or [[0.1, 0.0]]

    @contextmanager
    def fake_scope(*args, **kwargs):
        yield session

    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.session_scope", fake_scope
    )
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.init_db", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.embed_texts",
        lambda texts: embeddings * len(texts),
    )


def test_retrieve_returns_chunks_with_score_and_respects_top_k(monkeypatch):
    session = FakeSession(
        [FakeChunk(1, "a.txt", "contenido A"), FakeChunk(2, "a.txt", "contenido B")]
    )
    _patch(monkeypatch, session)
    result = retrieve("consulta", top_k=1)
    assert len(result) == 1
    assert result[0]["id"] == 1
    assert "score" in result[0]
    assert isinstance(result[0]["score"], float)


def test_retrieve_filters_by_source(monkeypatch):
    session = FakeSession(
        [
            FakeChunk(1, "a.txt", "de A"),
            FakeChunk(2, "b.txt", "de B"),
        ]
    )
    _patch(monkeypatch, session)
    result = retrieve("consulta", source="b.txt")
    assert len(result) == 1
    assert result[0]["source"] == "b.txt"


def test_retrieve_applies_min_score(monkeypatch, settings_env):
    settings_env(RAG_MIN_SCORE="0.9")
    # distance 0.2 -> score 0.8, que es < 0.9, así que no debe devolver nada.
    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    _patch(monkeypatch, session)
    result = retrieve("consulta")
    assert result == []


def test_retrieve_uses_cache_hit(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="true")
    cached = [
        {
            "id": 9,
            "source": "cache.txt",
            "content": "desde caché",
            "score": 0.99,
            "metadata": {},
        }
    ]

    def fake_cache_get(session, key):
        return cached

    def fake_cache_set(session, key, value):
        pass

    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve._cache_get", fake_cache_get
    )
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve._cache_set", fake_cache_set
    )

    session = FakeSession([])
    _patch(monkeypatch, session)
    result = retrieve("consulta")
    assert result == cached
    # No debería haber consultado a la tabla de chunks por caché hit.
    chunk_selects = [s for s in session.statements if "chunks" in s and "SELECT" in s]
    assert chunk_selects == []


def test_retrieve_stores_in_cache(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="true")
    stored = {}

    def fake_cache_get(session, key):
        return None

    def fake_cache_set(session, key, value):
        stored["key"] = key
        stored["value"] = value

    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve._cache_get", fake_cache_get
    )
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve._cache_set", fake_cache_set
    )

    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    _patch(monkeypatch, session)
    result = retrieve("consulta")
    assert stored["value"] == result
    assert stored["key"].startswith("retrieve:")


def test_semantic_search_returns_chunks_without_reformulation(monkeypatch):
    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    _patch(monkeypatch, session)
    out = semantic_search("consulta")
    assert out["found"] is True
    assert out["reformulated"] == "consulta"
    assert len(out["chunks"]) == 1


def test_semantic_search_reformulates_when_no_results(monkeypatch):
    session = FakeSession([])
    _patch(monkeypatch, session)
    reformulated = ["consulta reescrita"]

    def fake_chat(messages):
        return reformulated[0]

    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.chat_completion", fake_chat
    )
    # Segundo embed para la consulta reformulada
    calls = {"n": 0}

    def fake_embed(texts):
        calls["n"] += 1
        return [[0.1, 0.0]] * len(texts)

    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.embed_texts", fake_embed
    )
    out = semantic_search("consulta")
    assert out["reformulated"] == "consulta reescrita"
    assert calls["n"] == 2  # consulta original + reformulada


def test_rerank_disabled_returns_retrieve_order(monkeypatch):
    session = FakeSession(
        [
            FakeChunk(1, "a.txt", "uno"),
            FakeChunk(2, "a.txt", "dos"),
        ]
    )
    _patch(monkeypatch, session)
    result = rerank("consulta")
    assert [c["id"] for c in result] == [1, 2]


def test_cache_key_changes_with_min_score():
    from rag_agent_tool.retrieval.retrieve import _cache_key

    base = {
        "collection": "c",
        "embedding_model": "m",
        "embedding_dimension": 2,
        "min_score": 0.0,
    }
    key = _cache_key("q", 5, None, **base)
    assert _cache_key("q", 5, None, **{**base, "min_score": 0.5}) != key


def test_retrieve_cache_key_uses_real_embedding_dimension(monkeypatch):
    captured: dict = {}

    def fake_key(query, top_k, source, **kwargs):
        captured.update(kwargs)
        return "key"

    monkeypatch.setattr(retrieval_mod, "_cache_key", fake_key)
    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    _patch(monkeypatch, session, embeddings=[[0.1, 0.2, 0.3]])

    retrieve("consulta", use_cache=False)

    assert captured["embedding_dimension"] == 3
    assert captured["min_score"] == 0.0


def test_rerank_enabled_filters_and_reorders(monkeypatch, settings_env):
    settings_env(RAG_RERANK_ENABLED="true", RAG_RERANK_THRESHOLD="0.5")
    session = FakeSession(
        [
            FakeChunk(1, "a.txt", "texto sobre manzana"),
            FakeChunk(2, "a.txt", "texto sobre banana"),
        ]
    )
    _patch(monkeypatch, session)

    scores = {"manzana": 0.9, "banana": 0.2}

    def fake_chat(messages):
        content = messages[-1]["content"]
        for label, score in scores.items():
            if label in content:
                return str(score)
        return "0.0"

    monkeypatch.setattr("rag_agent_tool.retrieval.rerank.chat_completion", fake_chat)
    result = rerank("consulta")
    assert [c["id"] for c in result] == [1]
    assert result[0]["score"] == 0.9
