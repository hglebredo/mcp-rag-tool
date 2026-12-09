"""Generación determinista y citas (FEAT005 base).

Prueba Generator (singleton), prompt anti-alucinación, citas [n],
build_context y caché de respuestas (clave gen:). Sin BD ni LLM reales.
"""

from __future__ import annotations

import pytest

from rag_agent_tool.generation import generation as gen_mod
from rag_agent_tool.generation.generation import Generator
from rag_agent_tool.generation.prompt import build_context


CHUNKS = [
    {
        "id": 1,
        "source": "manual.pdf",
        "content": "El transporte por defecto es stdio.",
        "score": 0.9,
        "metadata": {},
    },
    {
        "id": 2,
        "source": "manual.pdf",
        "content": "MCP usa JSON-RPC sobre stdio.",
        "score": 0.8,
        "metadata": {},
    }
]


def test_answer_extracts_cited_sources(monkeypatch):
    monkeypatch.setattr(gen_mod, "retrieve", lambda *a, **k: list(CHUNKS))
    monkeypatch.setattr(
        gen_mod, "chat_completion", lambda messages, **kwargs: "Usa stdio [1]."
    )
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)
    result = gen.answer("¿transporte?")
    assert result["answer"] == "Usa stdio [1]."
    assert result["sources"] == [
        {"index": 1, "source": "manual.pdf", "score": 0.9, "chunk_id": 1}
    ]
    assert result["metadata"]["temperature"] == 0


def test_answer_without_context_does_not_call_llm(monkeypatch):
    monkeypatch.setattr(gen_mod, "retrieve", lambda *a, **k: [])

    def _fail(messages, **kwargs):  # pragma: no cover - debe no invocarse
        raise AssertionError("LLM no debe llamarse sin contexto")

    monkeypatch.setattr(gen_mod, "chat_completion", _fail)
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)
    result = gen.answer("¿sin datos?")
    assert "No encontré información suficiente" in result["answer"]
    assert result["sources"] == []


def test_build_context_numbers_chunks():
    ctx = build_context(CHUNKS)
    assert "[1] Fuente: manual.pdf" in ctx
    assert "[2] Fuente: manual.pdf" in ctx
    assert "El transporte por defecto es stdio." in ctx


def test_generator_is_singleton():
    assert Generator() is Generator()


def test_generator_answer_cites_sources(monkeypatch):
    calls = {"n": 0}

    def fake_chat(messages, **kwargs):
        calls["n"] += 1
        return "Usa stdio [1] y JSON-RPC [2]."

    monkeypatch.setattr(gen_mod, "chat_completion", fake_chat)
    gen = Generator()
    # Desactivar caché para probar generación real.
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)

    result = gen.answer("¿transporte?", chunks=CHUNKS, temperature=0.0)

    assert calls["n"] == 1
    assert result["answer"] == "Usa stdio [1] y JSON-RPC [2]."
    assert result["cached"] is False
    assert result["temperature"] == 0.0
    assert result["sources"] == [
        {"index": 1, "source": "manual.pdf", "score": 0.9, "chunk_id": 1},
        {"index": 2, "source": "manual.pdf", "score": 0.8, "chunk_id": 2},
    ]
    assert len(result["context_chunks"]) == 2


def test_generator_no_evidence_returns_message(monkeypatch):
    called = {"n": 0}

    def _fail(messages, **kwargs):
        called["n"] += 1
        raise AssertionError("LLM no debe llamarse sin evidencia")

    monkeypatch.setattr(gen_mod, "chat_completion", _fail)
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)

    result = gen.answer("¿sin datos?", chunks=[], temperature=0.0)

    assert called["n"] == 0
    assert "No encontré información suficiente" in result["answer"]
    assert result["sources"] == []
    assert result["context_chunks"] == []
    assert result["cached"] is False


def test_generator_cache_hit_returns_cached(monkeypatch):
    cached = {
        "question": "¿transporte?",
        "answer": "Respuesta en caché.",
        "sources": [],
        "context_chunks": [],
        "model": "gpt-4o-mini",
        "cached": False,
        "temperature": 0.0,
    }

    called = {"n": 0}

    def _fail(messages, **kwargs):
        called["n"] += 1
        raise AssertionError("LLM no debe llamarse con caché hit")

    monkeypatch.setattr(gen_mod, "chat_completion", _fail)
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: cached)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)

    result = gen.answer("¿transporte?", chunks=CHUNKS, temperature=0.0)

    assert called["n"] == 0
    assert result["answer"] == "Respuesta en caché."
    assert result["cached"] is True


def test_generator_cache_miss_stores_and_returns(monkeypatch):
    stored = {}

    def fake_chat(messages, **kwargs):
        return "Respuesta nueva [1]."

    monkeypatch.setattr(gen_mod, "chat_completion", fake_chat)
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)

    def fake_set(key, value):
        stored["key"] = key
        stored["value"] = value

    monkeypatch.setattr(gen, "_cache_set", fake_set)

    result = gen.answer("¿transporte?", chunks=CHUNKS, temperature=0.0)

    assert result["cached"] is False
    assert result["answer"] == "Respuesta nueva [1]."
    assert stored["key"].startswith("gen:")
    assert stored["value"]["answer"] == "Respuesta nueva [1]."


def test_generator_retrieves_when_chunks_omitted(monkeypatch):
    retrieved = {"n": 0}

    def fake_retrieve(query, *, top_k=None, source=None):
        retrieved["n"] += 1
        return list(CHUNKS)

    monkeypatch.setattr(gen_mod, "retrieve", fake_retrieve)

    def fake_chat(messages, **kwargs):
        return "stdio [1]."

    monkeypatch.setattr(gen_mod, "chat_completion", fake_chat)
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)

    result = gen.answer("¿transporte?", temperature=0.0)

    assert retrieved["n"] == 1
    assert result["answer"] == "stdio [1]."
    assert len(result["context_chunks"]) == 2


def test_answer_function_still_works(monkeypatch):
    """Retrocompatibilidad: Generator.answer (antes generator.answer) sigue."""
    from rag_agent_tool.generation import generation as gen_mod

    monkeypatch.setattr(gen_mod, "retrieve", lambda *a, **k: list(CHUNKS))
    monkeypatch.setattr(
        gen_mod, "chat_completion", lambda messages, **kwargs: "Usa stdio [1]."
    )
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)
    result = gen.answer("¿transporte?")
    assert result["answer"] == "Usa stdio [1]."
    assert result["metadata"]["temperature"] == 0


def _patch_generator_no_cache(monkeypatch):
    gen = Generator()
    monkeypatch.setattr(gen, "_cache_get", lambda key: None)
    monkeypatch.setattr(gen, "_cache_set", lambda key, value: None)
    return gen


def test_generator_forwards_temperature_to_llm(monkeypatch, settings_env):
    settings_env(RAG_LLM_TEMPERATURE="0.2")
    seen: dict = {}

    def fake_chat(messages, **kwargs):
        seen.update(kwargs)
        return "ok [1]."

    monkeypatch.setattr(gen_mod, "chat_completion", fake_chat)
    gen = _patch_generator_no_cache(monkeypatch)

    result = gen.answer("¿transporte?", chunks=CHUNKS, temperature=0.7)

    assert seen["temperature"] == 0.7
    assert result["temperature"] == 0.7
    assert result["metadata"]["temperature"] == 0.7


def test_generator_uses_settings_temperature_when_omitted(monkeypatch, settings_env):
    settings_env(RAG_LLM_TEMPERATURE="0.2")
    seen: dict = {}

    def fake_chat(messages, **kwargs):
        seen.update(kwargs)
        return "ok [1]."

    monkeypatch.setattr(gen_mod, "chat_completion", fake_chat)
    gen = _patch_generator_no_cache(monkeypatch)

    result = gen.answer("¿transporte?", chunks=CHUNKS)

    assert seen["temperature"] == 0.2
    assert result["temperature"] == 0.2


def test_gen_cache_key_includes_model_temperature_and_max_tokens():
    from rag_agent_tool.generation.generation import _gen_cache_key

    base = {"temperature": 0.0, "model": "m1", "max_tokens": 1024}
    key = _gen_cache_key("q", CHUNKS, **base)

    assert _gen_cache_key("q", CHUNKS, **{**base, "temperature": 0.5}) != key
    assert _gen_cache_key("q", CHUNKS, **{**base, "model": "m2"}) != key
    assert _gen_cache_key("q", CHUNKS, **{**base, "max_tokens": 512}) != key
