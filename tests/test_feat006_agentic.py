"""FEAT006 / US006: modo agéntico retrieve → grade → rewrite.

Prueba rag_answer_agentic (bucle con límite de pasos y degradación) y
resume_agentic. Todo inyectable: sin red ni BD.
"""

from __future__ import annotations

from rag_agent_tool.agent.agentic import (
    _grade,
    _rewrite_query,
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


def test_grade_detects_insufficient_answer():
    assert _grade("No encontré información suficiente en las fuentes.") is True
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


def test_rag_answer_agentic_rewrites_and_stops_at_limit():
    """Bucle: insuficiente → reescribe → retrieve → insuficiente → límite →
    degradado."""
    calls = {"retrieve": 0, "answer": 0, "rewrite": 0}

    def fake_retrieve(query, *, top_k=None, source=None):
        calls["retrieve"] += 1
        return [make_chunk(content="parcial")]

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        calls["answer"] += 1
        return {
            "answer": "No encontré información suficiente en las fuentes.",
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
            question=question,
            top_k=top_k,
            source=source,
            history=history,
            session_id=session_id,
        )
        return {"question": question, "answer": "ok"}

    monkeypatch.setattr("api.app.converse", fake_converse)

    with TestClient(app) as client:
        response = client.post(
            "/answer", json={"question": "q", "top_k": 3, "source": "s"}
        )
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
            question=question,
            top_k=top_k,
            source=source,
            history=history,
            session_id=session_id,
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
