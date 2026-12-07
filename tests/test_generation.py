"""Generación determinista y citas (FEAT001/FEAT005 base)."""

from __future__ import annotations

from rag_agent_tool.generation import generator

CHUNKS = [
    {
        "id": 1,
        "source": "manual.pdf",
        "content": "El transporte por defecto es stdio.",
        "score": 0.9,
        "metadata": {},
    }
]


def test_answer_extracts_cited_sources(monkeypatch):
    monkeypatch.setattr(generator, "retrieve", lambda *a, **k: list(CHUNKS))
    monkeypatch.setattr(generator, "chat_completion", lambda messages: "Usa stdio [1].")
    result = generator.answer("¿transporte?")
    assert result["answer"] == "Usa stdio [1]."
    assert result["sources"] == [
        {"index": 1, "source": "manual.pdf", "score": 0.9, "chunk_id": 1}
    ]
    assert result["metadata"]["temperature"] == 0


def test_answer_without_context_does_not_call_llm(monkeypatch):
    monkeypatch.setattr(generator, "retrieve", lambda *a, **k: [])

    def _fail(messages):  # pragma: no cover - debe no invocarse
        raise AssertionError("LLM no debe llamarse sin contexto")

    monkeypatch.setattr(generator, "chat_completion", _fail)
    result = generator.answer("¿sin datos?")
    assert "No encontré información suficiente" in result["answer"]
    assert result["sources"] == []
