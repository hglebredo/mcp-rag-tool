"""US010: soportar errores transitorios del LLM y de embeddings."""

from __future__ import annotations

from types import SimpleNamespace

from rag_agent_tool.utils.llm import chat_completion


def test_us010_settings_read_spec_variables(settings_env):
    settings = settings_env(
        RAG_LLM_MAX_RETRIES="2",
        RAG_LLM_TIMEOUT_SECONDS="5",
        RAG_EMBEDDING_TIMEOUT_SECONDS="5",
    )
    assert settings.llm_max_retries == 2
    assert settings.llm_timeout_seconds == 5.0
    assert settings.embedding_timeout_seconds == 5.0


def test_us010_transient_transport_error_is_retried(monkeypatch):
    """Un transporte que falla con un error transitorio se reintenta (backoff)."""

    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("rate limit exceeded")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    flaky = FlakyCompletions()
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=flaky.create))
    )
    monkeypatch.setattr(
        "rag_agent_tool.utils.llm.get_llm_client", lambda **kwargs: fake_client
    )
    sleeps: list[float] = []
    monkeypatch.setattr(
        "rag_agent_tool.utils.retry.time.sleep", lambda s: sleeps.append(s)
    )

    text = chat_completion([{"role": "user", "content": "q"}])
    assert text == "ok"
    assert flaky.calls == 2  # reintento, no fallo inmediato
    assert len(sleeps) == 1  # backoff entre el fallo y el reintento
