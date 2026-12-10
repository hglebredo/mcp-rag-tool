"""LLMClient.call: delegación, circuit breaker, envoltura de errores, métricas."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from openai import OpenAIError

from rag_agent_tool.observability.metrics import (
    render_metrics,
)
from rag_agent_tool.utils.circuit_breaker import CircuitState
from rag_agent_tool.utils.llm import LLMClient


def _fake_client(monkeypatch, responses: list[str] | None = None, fail=None):
    """Instala un cliente OpenAI falso y devuelve el registro de llamadas."""
    calls: list[dict] = []

    class FakeCompletions:
        def __init__(self):
            self._responses = list(responses or ["respuesta"])
            self._fail = fail

        def create(self, **kwargs):
            calls.append(kwargs)
            if self._fail is not None:
                raise self._fail
            if not self._responses:
                raise AssertionError("sin respuestas pre-scripteadas")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self._responses.pop(0)))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )
    return calls, fake_client


# ---------------------------------------------------------------------------
# Delegación y happy path
# ---------------------------------------------------------------------------


def test_llm_client_call_delegates_to_chat_completion(monkeypatch):
    calls, _ = _fake_client(monkeypatch, responses=["hola mundo"])
    client = LLMClient(component="test")

    text = client.call([{"role": "user", "content": "dime algo"}])

    assert text == "hola mundo"
    assert len(calls) == 1
    assert calls[0]["messages"] == [{"role": "user", "content": "dime algo"}]


def test_llm_client_call_records_tokens_and_cost(monkeypatch):
    _, _ = _fake_client(monkeypatch, responses=["respuesta corta"])
    client = LLMClient(component="test")

    client.call([{"role": "user", "content": "una pregunta"}])

    out = render_metrics()
    assert "rag_llm_tokens_total" in out
    assert 'component="test"' in out
    assert "rag_llm_estimated_cost_usd_total" in out


# ---------------------------------------------------------------------------
# Circuit breaker integrado
# ---------------------------------------------------------------------------


def test_llm_client_call_breaks_when_open(monkeypatch):
    """Tras agotar el umbral, el client rechaza con OpenAIError sin llamar al proveedor."""
    provider_calls = {"n": 0}

    class AlwaysFails:
        def create(self, **kwargs):
            provider_calls["n"] += 1
            raise OpenAIError("rate limit exceeded")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=AlwaysFails()))
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )

    client = LLMClient(component="test", failure_threshold=1, recovery_timeout=60.0)

    # Primera llamada: falla (con reintentos internos de with_retry) y abre el breaker.
    with pytest.raises(OpenAIError, match="rate limit exceeded"):
        client.call([{"role": "user", "content": "x"}])
    assert client._breaker.state == CircuitState.OPEN
    calls_before_open = provider_calls["n"]
    assert calls_before_open >= 1  # con reintentos internos, puede ser > 1

    # Segunda llamada: el breaker está abierto, rechaza sin llamar al proveedor.
    with pytest.raises(OpenAIError, match="Circuit breaker abierto"):
        client.call([{"role": "user", "content": "x"}])
    assert provider_calls["n"] == calls_before_open  # no se incrementó


# ---------------------------------------------------------------------------
# Envoltura de errores inesperados
# ---------------------------------------------------------------------------


def test_llm_client_call_wraps_unexpected_errors(monkeypatch):
    """Errores no-OpenAI se envuelven en OpenAIError y cuentan como fallo."""
    _, _ = _fake_client(monkeypatch, responses=["ok"])
    client = LLMClient(component="test", failure_threshold=3, recovery_timeout=60.0)

    class Boom:
        def create(self, **kwargs):
            raise RuntimeError("conexión caída por DNS")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=Boom()))
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )

    with pytest.raises(OpenAIError, match="Error inesperado del proveedor LLM"):
        client.call([{"role": "user", "content": "x"}])
    assert client._breaker.failures == 1


def test_llm_client_call_propagates_openai_error(monkeypatch):
    """OpenAIError del proveedor se propaga tal cual (no se doblemente envuelve)."""
    _, _ = _fake_client(monkeypatch, responses=["ok"])
    client = LLMClient(component="test", failure_threshold=3, recovery_timeout=60.0)

    class OpenAIBoom:
        def create(self, **kwargs):
            raise OpenAIError("modelo no encontrado")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=OpenAIBoom()))
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )

    with pytest.raises(OpenAIError, match="modelo no encontrado"):
        client.call([{"role": "user", "content": "x"}])
