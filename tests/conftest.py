"""Fixtures comunes: mocks de BD/LLM para tests sin credentials."""

from __future__ import annotations

import pytest


@pytest.fixture
def fake_retrieve(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    chunks = [
        {
            "id": 1,
            "source": "manual.pdf",
            "content": "El servidor MCP expone siete herramientas.",
            "score": 0.93,
            "metadata": {},
        },
        {
            "id": 2,
            "source": "manual.pdf",
            "content": "El transporte por defecto es stdio.",
            "score": 0.87,
            "metadata": {},
        },
    ]
    monkeypatch.setattr(
        "rag_agent_tool.agent.tools.retrieve", lambda *a, **k: list(chunks)
    )
    return chunks
