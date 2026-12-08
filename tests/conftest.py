"""Fixtures comunes: aíslan la configuración y mockean BD/LLM.

Los tests no deben depender del ``.env`` local: el archivo se desactiva antes
de instanciar ``Settings`` y se fija un baseline determinista. Cada test
arranca además con la caché de settings y las métricas limpias.
"""

from __future__ import annotations

import os

import pytest

# Desactivar la carga de .env antes de que ningún test cree Settings.
from config.settings import Settings
from tests.fakes import FakeChat

Settings.model_config["env_file"] = None

# Baseline de entorno: los valores del desarrollador no alteran la suite.
# Los tests que necesiten otra cosa usan la fixture `settings_env`.
_TEST_ENV = {
    "RAG_AGENTIC_ENABLED": "false",
    "RAG_RERANK_ENABLED": "false",
    "RAG_SESSION_ENABLED": "false",
    "RAG_ALLOW_WEB": "false",
    "RAG_ALLOW_SCRAPING": "false",
    # Puerto cerrado a propósito: un test que toque la BD debe fallar rápido
    # en vez de escribir en la base de datos de desarrollo.
    "RAG_DATABASE_URL": "postgresql+psycopg://postgres:postgres@127.0.0.1:1/rag_test",
}
os.environ.update(_TEST_ENV)


@pytest.fixture(autouse=True)
def _isolated_settings_and_metrics():
    """Resetea settings y métricas antes y después de cada test."""
    from config.settings import reset_settings
    from rag_agent_tool.observability.metrics import reset_metrics

    reset_settings()
    reset_metrics()
    yield
    reset_settings()
    reset_metrics()


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch):
    """Aplica variables RAG_* y refresca la caché de `get_settings`.

    Complementa el baseline de ``conftest``: el ``.env`` está desactivado y
    solo cuentan las variables de entorno de este fixture.
    """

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


@pytest.fixture(scope="function")
def fake_chat() -> FakeChat:
    """Transporte LLM con veredictos positivos; aislado por test."""
    return FakeChat(verdicts=True)
