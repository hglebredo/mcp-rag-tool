"""FEAT010: reintentos con backoff ante errores transitorios (LLM/embeddings)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_agent_tool.utils.retry import is_transient, with_retry


def test_is_transient_detects_transient_markers():
    assert is_transient(RuntimeError("429 rate limit exceeded"))
    assert is_transient(RuntimeError("timeout of 10s exceeded"))
    assert is_transient(RuntimeError("server error 503"))
    assert is_transient(RuntimeError("temporarily unavailable"))
    assert not is_transient(ValueError("bad argument"))
    assert not is_transient(RuntimeError("model not found"))


def test_with_retry_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setattr("rag_agent_tool.utils.retry.time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("rate limit exceeded")
        return "ok"

    result = with_retry(flaky, max_retries=3, backoff_seconds=0.5)
    assert result == "ok"
    assert calls["n"] == 2


def test_with_retry_raises_after_exhausting_retries(monkeypatch):
    monkeypatch.setattr("rag_agent_tool.utils.retry.time.sleep", lambda s: None)
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise RuntimeError("503 service unavailable")

    with pytest.raises(RuntimeError):
        with_retry(always_fails, max_retries=2, backoff_seconds=0.1)
    assert calls["n"] == 3  # max_retries + 1 intentos


def test_with_retry_does_not_retry_non_transient():
    calls = {"n": 0}

    def bad():
        calls["n"] += 1
        raise ValueError("boom")

    with pytest.raises(ValueError):
        with_retry(bad, max_retries=3, backoff_seconds=0.1)
    assert calls["n"] == 1


def test_settings_read_resilience_variables(settings_env):
    settings = settings_env(
        RAG_LLM_MAX_RETRIES="5",
        RAG_LLM_TIMEOUT_SECONDS="42",
        RAG_EMBEDDING_TIMEOUT_SECONDS="7",
    )
    assert settings.llm_max_retries == 5
    assert settings.llm_timeout_seconds == 42.0
    assert settings.embedding_timeout_seconds == 7.0


def test_get_llm_client_reuses_per_configuration(monkeypatch):
    """Un cliente se reutiliza por configuración; chat y embeddings difieren."""
    created: list[dict] = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr("rag_agent_tool.utils.llm.OpenAI", FakeOpenAI)
    from rag_agent_tool.utils.llm import _CLIENT_CACHE, get_llm_client

    # Aísla el cache de clientes del resto de la suite (otro test puede haber
    # rellenado el cache con un cliente falso de una configuración distinta).
    _CLIENT_CACHE.clear()

    client_chat = get_llm_client()
    client_chat_again = get_llm_client()  # reutiliza el mismo cliente
    assert client_chat is client_chat_again
    assert created[0]["timeout"] == 120.0

    # Embeddings: configuración distinta (timeout 60), cliente propio.
    client_emb = get_llm_client(for_embeddings=True)
    assert client_emb is not client_chat
    assert created[1]["timeout"] == 60.0


def test_chat_completion_retries_transient_errors(monkeypatch):
    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("rate limit exceeded")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="hola"))]
            )

    flaky = FlakyCompletions()
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=flaky.create))
    )
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )
    monkeypatch.setattr("rag_agent_tool.utils.retry.time.sleep", lambda s: None)
    from rag_agent_tool.utils.llm import chat_completion

    text = chat_completion([{"role": "user", "content": "q"}])
    assert text == "hola"
    assert flaky.calls == 2


def test_embed_texts_retries_transient_errors(monkeypatch):
    class FlakyEmbeddings:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("timeout while embedding")
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])

    flaky = FlakyEmbeddings()
    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(create=flaky.create)
    )
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )
    monkeypatch.setattr("rag_agent_tool.utils.retry.time.sleep", lambda s: None)
    from rag_agent_tool.utils.llm import embed_texts

    result = embed_texts(["a", "b"])
    assert result == [[0.1, 0.2]]
    assert flaky.calls == 2