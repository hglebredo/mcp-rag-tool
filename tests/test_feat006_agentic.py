"""FEAT006 / US006: modo agéntico retrieve → grade → rewrite.

Prueba rag_answer_agentic (bucle con límite de pasos y degradación) y
resume_agentic. Todo inyectable: sin red ni BD.
"""

from __future__ import annotations

from rag_agent_tool.agent.agentic import (
    _grade,
    _rewrite_query,
    converse,
    rag_answer_agentic,
    resume_agentic,
)


def make_chunk(source="manual.pdf", content="contenido", score=0.9, chunk_id=1):
    return {
        "id": chunk_id,
        "source": source,
        "content": content,
        "score": score,
        "metadata": {},
    }


class FakeGenerator:
    """Generator mínimo para la ruta sin agente."""

    def __init__(self):
        self.calls = []

    def answer(self, question, *, top_k=None, source=None):
        self.calls.append((question, top_k, source))
        return {
            "question": question,
            "answer": "Respuesta directa.",
            "sources": [],
            "context_chunks": [],
            "model": "m",
            "cached": False,
            "temperature": 0.0,
        }


def test_grade_detects_insufficient_answer():
    assert _grade("No encontré información suficiente en las fuentes para responder.") is True
    assert _grade("La respuesta es clara aquí.") is False


def test_grade_custom_fn_is_used():
    custom = lambda text: len(text) < 5  # noqa: E731
    assert _grade("hola", grade_fn=custom) is True
    assert _grade("respuesta larga suficiente", grade_fn=custom) is False


def test_rewrite_query_uses_injected_fn():
    def fake_rewrite(question, previous):
        return f"reescrita: {question}"

    result = _rewrite_query("¿qué es?", "insuficiente", rewrite_fn=fake_rewrite)
    assert result == "reescrita: ¿qué es?"


def test_rewrite_query_falls_back_to_chat(monkeypatch):
    calls = {"n": 0}

    def fake_chat(messages):
        calls["n"] += 1
        return "consulta reescrita por chat"

    result = _rewrite_query("¿qué es?", "insuficiente", chat_fn=fake_chat)
    assert calls["n"] == 1
    assert result == "consulta reescrita por chat"


def test_converse_with_agentic_disabled_uses_generator(monkeypatch, settings_env):
    """La ruta por defecto (agente apagado) responde sin pasar por el bucle."""
    settings_env(RAG_AGENTIC_ENABLED="false")

    fake = FakeGenerator()
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: fake
    )

    result = converse(
        "¿transporte?",
        top_k=2,
        source="manual.pdf",
        session_id="ses-1",
        history=[{"role": "user", "content": "antes"}],
    )

    assert fake.calls == [("¿transporte?", 2, "manual.pdf")]
    assert result["answer"] == "Respuesta directa."
    assert result["agentic"] == {"enabled": False, "steps": 1}
    assert result["session_id"] == "ses-1"
    assert result["history"] == [
        {"role": "user", "content": "antes"},
        {"role": "user", "content": "¿transporte?"},
        {"role": "assistant", "content": "Respuesta directa."},
    ]


def test_converse_persists_turns_when_session_enabled(monkeypatch, settings_env):
    settings_env(RAG_AGENTIC_ENABLED="false", RAG_SESSION_ENABLED="true")
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: FakeGenerator()
    )
    saved: dict = {}
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._session_set",
        lambda session_id, turns: saved.update(
            session_id=session_id, turns=turns
        ),
    )

    converse("¿transporte?", session_id="s1", history=[{"role": "user", "content": "antes"}])

    assert saved["session_id"] == "s1"
    assert saved["turns"] == [
        {"role": "user", "content": "antes"},
        {"role": "user", "content": "¿transporte?"},
        {"role": "assistant", "content": "Respuesta directa."},
    ]


def test_converse_does_not_persist_without_session_enabled(monkeypatch):
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: FakeGenerator()
    )
    calls: list[tuple] = []
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._session_set",
        lambda session_id, turns: calls.append((session_id, turns)),
    )

    converse("¿transporte?", session_id="s1")

    assert calls == []


def test_converse_survives_session_persist_failure(monkeypatch, settings_env):
    settings_env(RAG_AGENTIC_ENABLED="false", RAG_SESSION_ENABLED="true")
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: FakeGenerator()
    )

    def boom(session_id, turns):
        raise RuntimeError("BD caída")

    monkeypatch.setattr("rag_agent_tool.agent.agentic._session_set", boom)

    result = converse("¿transporte?", session_id="s1")

    assert result["answer"] == "Respuesta directa."


def test_persist_session_trims_to_max_turns(monkeypatch, settings_env):
    settings_env(
        RAG_AGENTIC_ENABLED="false",
        RAG_SESSION_ENABLED="true",
        RAG_SESSION_MAX_TURNS="2",
    )
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: FakeGenerator()
    )
    saved: dict = {}
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._session_set",
        lambda session_id, turns: saved.update(turns=turns),
    )

    history = [{"role": "user", "content": f"turno {i}"} for i in range(5)]
    converse("último", session_id="s1", history=history)

    assert len(saved["turns"]) == 2
    assert saved["turns"][-1]["content"] == "Respuesta directa."


def test_rag_answer_agentic_stops_on_sufficient_answer():
    calls = {"retrieve": 0, "answer": 0}

    def fake_retrieve(query, *, top_k=None, source=None):
        calls["retrieve"] += 1
        return [make_chunk(content="el transporte es stdio")]

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        calls["answer"] += 1
        return {
            "answer": "El transporte es stdio.",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    result = rag_answer_agentic(
        "¿transporte?",
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        max_steps=3,
    )

    assert calls["retrieve"] == 1
    assert calls["answer"] == 1
    assert result["agentic"]["enabled"] is True
    assert result["agentic"]["steps"] == 1
    assert result["agentic"]["degraded"] is False
    assert result["answer"] == "El transporte es stdio."


def test_rag_answer_agentic_persists_turns_when_session_enabled(
    monkeypatch, settings_env
):
    settings_env(RAG_SESSION_ENABLED="true")
    saved: dict = {}
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._session_set",
        lambda session_id, turns: saved.update(
            session_id=session_id, turns=turns
        ),
    )

    def fake_retrieve(query, *, top_k=None, source=None):
        return [make_chunk(content="datos")]

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        return {
            "answer": "Respuesta agéntica.",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    rag_answer_agentic(
        "¿transporte?",
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        max_steps=1,
        session_id="s1",
    )

    assert saved["session_id"] == "s1"
    assert saved["turns"] == [
        {"role": "user", "content": "¿transporte?"},
        {"role": "assistant", "content": "Respuesta agéntica."},
    ]


def test_rag_answer_agentic_rewrites_and_stops_at_limit():
    """Bucle: insuficiente → reescribe → retrieve → insuficiente → límite → degradado."""
    calls = {"retrieve": 0, "answer": 0, "rewrite": 0}

    def fake_retrieve(query, *, top_k=None, source=None):
        calls["retrieve"] += 1
        return [make_chunk(content="parcial")]

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        calls["answer"] += 1
        return {
            "answer": "No encontré información suficiente en las fuentes para responder.",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    def fake_rewrite(question, previous):
        calls["rewrite"] += 1
        return f"reescrita ({calls['rewrite']})"

    result = rag_answer_agentic(
        "¿compuesta?",
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        rewrite_fn=fake_rewrite,
        max_steps=2,
    )

    assert calls["retrieve"] == 2  # una por paso
    assert calls["answer"] == 2
    assert calls["rewrite"] == 1  # reescritura entre pasos
    assert result["agentic"]["enabled"] is True
    assert result["agentic"]["steps"] == 2
    assert result["agentic"]["degraded"] is True  # límite alcanzado sin éxito
    assert result["agentic"]["final_query"] == "reescrita (1)"
    # La degradación devuelve una respuesta honesta, no un AssertError.
    assert result["answer"] == "No encontré información suficiente en las fuentes para responder."


def test_grade_uses_insufficient_text():
    from rag_agent_tool.agent.agentic import _grade

    assert _grade("No encontré información suficiente en las fuentes para responder.") is True
    assert _grade("La respuesta es clara aquí.") is False


def test_degrade_returns_message_when_loop_exhausted(monkeypatch):
    """El bucle agotado devuelve una respuesta degradada, no se lanza."""

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        return {
            "answer": "algo",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._default_generator", lambda: type("G", (), {"answer": fake_answer})()
    )
    # Nunca converge: el judge marca siempre como insuficiente.
    result = rag_answer_agentic(
        "¿q?",
        retrieve_fn=lambda q, *, top_k=None, source=None: [make_chunk()],
        answer_fn=lambda q, *, top_k=None, source=None, chunks=None: {
            "answer": "No encontré información suficiente en las fuentes para responder.",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        },
        max_steps=1,
    )
    assert result["agentic"]["degraded"] is True
    assert result["agentic"]["message"] == "No encontré información suficiente en las fuentes para responder."
    assert result["answer"] == "No encontré información suficiente en las fuentes para responder."


def test_rag_answer_agentic_injects_chunks_into_answer():
    """Verifica que answer_fn recibe los chunks recuperados."""
    received = {}

    def fake_retrieve(query, *, top_k=None, source=None):
        return [make_chunk(content="datos")]

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        received["chunks"] = chunks
        return {
            "answer": "ok",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    rag_answer_agentic(
        "q",
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        max_steps=1,
    )

    assert received["chunks"][0]["content"] == "datos"


def test_resume_agentic_returns_not_resumed():
    result = resume_agentic("sesion-1")
    assert result["session_id"] == "sesion-1"
    assert result["resumed"] is False
    assert result["agentic"]["enabled"] is True
    assert result["agentic"]["steps"] == 0


def test_api_answer_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import app

    calls: dict = {}

    def fake_converse(
        question,
        *,
        top_k=None,
        source=None,
        history=None,
        session_id=None,
    ):
        calls.update(
            question=question, top_k=top_k, source=source, history=history, session_id=session_id
        )
        return {"question": question, "answer": "ok"}

    monkeypatch.setattr("api.app.converse", fake_converse)

    with TestClient(app) as client:
        response = client.post("/answer", json={"question": "q", "top_k": 3, "source": "s"})
    assert response.status_code == 200
    assert calls["question"] == "q"
    assert calls["top_k"] == 3
    assert calls["source"] == "s"


def test_api_answer_endpoint_with_agentic(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import app

    calls: dict = {}

    def fake_agentic(
        question,
        *,
        top_k=None,
        source=None,
        history=None,
        session_id=None,
    ):
        calls.update(
            question=question, top_k=top_k, source=source, history=history, session_id=session_id
        )
        return {"question": question, "answer": "ok (agenteico)"}

    monkeypatch.setattr("api.app.rag_answer_agentic", fake_agentic)

    with TestClient(app) as client:
        response = client.post(
            "/answer", json={"question": "q", "top_k": 2, "agentic": True}
        )
    assert response.status_code == 200
    assert calls["question"] == "q"
    assert calls["top_k"] == 2
    assert calls["source"] is None
