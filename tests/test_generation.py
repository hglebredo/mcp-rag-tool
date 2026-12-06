"""Generación determinista y citas (FEAT001/FEAT005 base).

La única API pública del módulo de generación es la clase ``Generator``
(consolidación: se eliminó la función ``answer`` duplicada).
"""

from __future__ import annotations

from rag_agent_tool.generation import Generator

CHUNKS = [
    {
        "id": 1,
        "source": "manual.pdf",
        "content": "El transporte por defecto es stdio.",
        "score": 0.9,
        "metadata": {},
    }
]


def test_answer_extracts_cited_sources(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="false")
    monkeypatch.setattr(
        "rag_agent_tool.generation.generator.retrieve",
        lambda *a, **k: list(CHUNKS),
    )
    monkeypatch.setattr(
        "rag_agent_tool.generation.generator.chat_completion",
        lambda messages: "Usa stdio [1].",
    )
    gen = Generator()
    result = gen.answer("¿transporte?")
    assert result["answer"] == "Usa stdio [1]."
    assert result["sources"] == [
        {"index": 1, "source": "manual.pdf", "score": 0.9, "chunk_id": 1}
    ]
    assert result["temperature"] == 0.0
    assert result["cached"] is False


def test_answer_without_context_does_not_call_llm(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="false")

    def _fail(messages):  # pragma: no cover - debe no invocarse
        raise AssertionError("LLM no debe llamarse sin contexto")

    monkeypatch.setattr(
        "rag_agent_tool.generation.generator.retrieve",
        lambda *a, **k: [],
    )
    monkeypatch.setattr("rag_agent_tool.generation.generator.chat_completion", _fail)
    gen = Generator()
    result = gen.answer("¿sin datos?")
    assert "No encontré información suficiente" in result["answer"]
    assert result["sources"] == []
    assert result["context_chunks"] == []
