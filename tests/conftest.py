"""Fixtures comunes: mocks de BD/LLM para tests sin credentials."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_metrics():
    """Aísla las métricas entre pruebas (los counters son globales)."""
    from rag_agent_tool.observability.metrics import reset_metrics

    reset_metrics()
    yield


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch):
    """Aplica variables RAG_* y refresca la caché de `get_settings`."""
    from config.settings import get_settings, reset_settings

    def _apply(**values: object):
        for key, value in values.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            monkeypatch.setenv(key, str(value))
        reset_settings()
        return get_settings()

    reset_settings()
    yield _apply
    reset_settings()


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
