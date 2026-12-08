"""FEAT004 / US004: recuperación semántica con pgvector, caché, min_score y rerank.

Prueba retrieve (top_k, filtro por source, min_score, caché), semantic_search
(reformulación cuando no hay resultados) y rerank opcional. Sin BD ni LLM reales.
"""

from __future__ import annotations

from sqlalchemy import delete

from db.models import CacheEntry
from rag_agent_tool.retrieval import retrieve as retrieval_mod
from rag_agent_tool.retrieval.retrieve import retrieve, semantic_search
from rag_agent_tool.retrieval.rerank import rerank
from tests.conftest import settings_env
from tests.fakes import FakeSession, install_fake_session


class FakeChunk:
    def __init__(self, id_, source, content, metadata=None, embedding=None):
        self.id = id_
        self.source = source
        self.content = content
        self.metadata_ = metadata or {}
        self.embedding = embedding or [0.1, 0.0]


def _patch(monkeypatch, session, embeddings=None):
    embeddings = embeddings or [[0.1, 0.0]]

    # La caché vive en un módulo compartido (retrieval.cache); retrieve() la
    # reutiliza importando cache_get/cache_set en su propio namespace. Cada test
    # parte de un miss: cache_get → None, cache_set → no-op.
    monkeypatch.setattr(retrieval_mod, "cache_get", lambda key: None)
    monkeypatch.setattr(retrieval_mod, "cache_set", lambda *a, **k: None)
    install_fake_session(monkeypatch, session, retrieval_mod)
    monkeypatch.setattr(
        retrieval_mod, "embed_texts", lambda texts: embeddings * len(texts)
    )
    session.execute(delete(CacheEntry))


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

    session = FakeSession([])
    _patch(monkeypatch, session)  # session + caché default miss/no-op

    # Este test quiere un HIT de caché, así que sobrescribe _patch (que deja la
    # caché en miss). retrieve() usa cache_get/cache_set en su namespace propio.
    monkeypatch.setattr(retrieval_mod, "cache_get", lambda key: cached)
    monkeypatch.setattr(retrieval_mod, "cache_set", lambda *a, **k: None)

    result = retrieve("consulta")
    assert result == cached
    # No debería haber consultado a la tabla de chunks por caché hit.
    chunk_selects = [
        s for s in session.statements if "chunks" in str(s) and "SELECT" in str(s)
    ]
    assert chunk_selects == []


def test_retrieve_stores_in_cache(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="true")
    stored = {}

    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    _patch(monkeypatch, session)  # session + caché default miss/no-op

    # Este test quiere que retrieve() *guarde* en caché. _patch deja cache_set en
    # no-op, así que se sobrescribe para capturar el valor.
    def fake_cache_get(key):
        return None

    def fake_cache_set(key, value):
        stored["key"] = key
        stored["value"] = value

    monkeypatch.setattr(retrieval_mod, "cache_get", fake_cache_get)
    monkeypatch.setattr(retrieval_mod, "cache_set", fake_cache_set)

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
        "min_score": 0.0,
    }
    key = _cache_key("q", 5, None, **base)
    assert _cache_key("q", 5, None, **{**base, "min_score": 0.5}) != key
    assert _cache_key("q", 5, None, **{**base, "collection": "otro"}) != key
    assert _cache_key("q", 5, None, **{**base, "embedding_model": "otro"}) != key


def test_retrieve_cache_hit_does_not_call_embedding(monkeypatch, settings_env):
    """El embedding se calcula solo en un miss; un hit no lo paga."""
    settings_env(RAG_CACHE_ENABLED="true")

    embed_calls: list[str] = []

    def fake_embed(texts):
        embed_calls.extend(texts)
        return [[0.1, 0.2, 0.3]] * len(texts)

    monkeypatch.setattr(retrieval_mod, "embed_texts", fake_embed)

    session = FakeSession([FakeChunk(1, "a.txt", "contenido A")])
    install_fake_session(monkeypatch, session, retrieval_mod)

    cached = [
        {
            "id": 9,
            "source": "cache.txt",
            "content": "desde caché",
            "score": 0.99,
            "metadata": {},
        }
    ]
    calls = {"n": 0}

    def fake_cache_get(key):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return cached

    monkeypatch.setattr(retrieval_mod, "cache_get", fake_cache_get)
    monkeypatch.setattr(retrieval_mod, "cache_set", lambda *a, **k: None)

    # Primera llamada: miss → el embedding se calcula una vez.
    result = retrieve("consulta")
    assert len(embed_calls) == 1  # una sola llamada de embedding para el miss
    assert result != cached

    # Segunda llamada: hit de caché → cero llamadas de embedding.
    embed_calls.clear()
    result = retrieve("consulta")
    assert len(embed_calls) == 0
    assert result == cached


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
