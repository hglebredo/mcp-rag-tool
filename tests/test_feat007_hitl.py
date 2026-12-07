"""FEAT007 / US007: human-in-the-loop (HITL).

Prueba la pausa antes de generar (``hitl=True`` o ``RAG_AGENTIC_HITL=true``)
y la reanudación con ``HumanDecision`` (aprobar / rechazar / editar).
Todo inyectable: sin red ni BD.
"""

from __future__ import annotations

from rag_agent_tool.agent.agentic import rag_answer_agentic, resume_agentic
from rag_agent_tool.agent.hitl import HumanDecision


def make_chunk(i: int = 1) -> dict:
    return {"id": i, "source": "manual.pdf", "text": f"contenido {i}", "score": 0.9}


def fake_retrieve(query, *, top_k=None, source=None):
    return [make_chunk(1)]


def fake_answer(question, *, top_k=None, source=None, chunks=None):
    return {
        "answer": "El transporte es stdio.",
        "sources": [],
        "context_chunks": chunks or [],
        "model": "m",
        "temperature": 0.0,
    }


def pause(question="¿transporte?", **kwargs):
    """Ejecuta el bucle agéntico con ``hitl=True`` y devuelve el pending."""
    result = rag_answer_agentic(
        question,
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        max_steps=2,
        hitl=True,
        **kwargs,
    )
    assert result["pending_approval"] is True
    assert result["answer"] is None
    assert result["approved"] is None
    assert result["pending"] is not None
    return result


def test_hitl_pause_returns_pending_without_answer():
    result = pause()
    state = result["pending"]
    assert state["action"] == "answer"
    assert state["question"] == "¿transporte?"
    assert len(state["chunks"]) == 1
    assert len(state["steps"]) >= 1


def test_hitl_pause_does_not_call_answer():
    """En el modo HITL no se genera respuesta antes de la aprobación."""
    calls = {"answer": 0}

    def counting_answer(question, *, top_k=None, source=None, chunks=None):
        calls["answer"] += 1
        return {
            "answer": "ok",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    result = rag_answer_agentic(
        "¿transporte?",
        retrieve_fn=fake_retrieve,
        answer_fn=counting_answer,
        hitl=True,
        max_steps=2,
    )
    assert calls["answer"] == 0
    assert result["pending_approval"] is True
    assert result["answer"] is None


def test_hitl_pause_proposes_chunks_and_steps():
    result = pause()
    assert result["proposed_chunks"] == [make_chunk(1)]
    assert result["query"] == "¿transporte?"
    assert result["retrieval_steps"] == 1


def test_resume_approve_generates_answer():
    result = pause()
    state = result["pending"]
    final = resume_agentic(state, HumanDecision(approved=True), answer_fn=fake_answer)
    assert final["answer"] == "El transporte es stdio."
    assert final["approved"] is True
    assert final["rejected"] is False


def test_resume_approve_with_dict_decision():
    result = pause()
    final = resume_agentic(result["pending"], {"approved": True}, answer_fn=fake_answer)
    assert final["answer"] == "El transporte es stdio."


def test_resume_reject_returns_no_answer():
    result = pause()
    final = resume_agentic(
        result["pending"], HumanDecision(approved=False, note="no")
    )
    assert final["answer"] is None
    assert final["rejected"] is True
    assert final["approved"] is False
    assert final["note"] == "no"


def test_resume_edited_answer_skips_llm():
    result = pause()
    final = resume_agentic(
        result["pending"],
        HumanDecision(approved=True, edited_answer="Respuesta del humano."),
    )
    assert final["answer"] == "Respuesta del humano."
    assert final["edited_answer"] is True
    assert final["rejected"] is False


def test_resume_edited_chunks_uses_edit():
    result = pause()
    edited = [make_chunk(2)]
    received: dict = {}

    def recording_answer(question, *, top_k=None, source=None, chunks=None):
        received["chunks"] = chunks
        return {
            "answer": "ok",
            "sources": [],
            "context_chunks": chunks or [],
            "model": "m",
            "temperature": 0.0,
        }

    final = resume_agentic(
        result["pending"],
        HumanDecision(approved=True, edited_chunks=edited),
        answer_fn=recording_answer,
    )
    assert received["chunks"] == edited
    assert final["answer"] == "ok"


def test_pending_serializable_roundtrip():
    from rag_agent_tool.agent.hitl import PendingApproval

    result = pause(session_id="s1")
    state = result["pending"]
    restored = PendingApproval.from_dict(state)
    assert restored.action.value == "answer"
    assert restored.session_id == "s1"
    assert restored.question == "¿transporte?"
    data = restored.to_dict()
    assert data["action"] == "answer"
    assert data["session_id"] == "s1"


def test_resume_persists_turns_when_session_enabled(monkeypatch, settings_env):
    settings_env(RAG_SESSION_ENABLED="true")
    result = pause(session_id="s1")
    saved: dict = {}
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic._session_set",
        lambda session_id, turns: saved.update(
            session_id=session_id, turns=turns
        ),
    )

    resume_agentic(result["pending"], HumanDecision(approved=True), answer_fn=fake_answer)

    assert saved["session_id"] == "s1"
    assert saved["turns"] == [
        {"role": "user", "content": "¿transporte?"},
        {"role": "assistant", "content": "El transporte es stdio."},
    ]


def test_hitl_via_settings(monkeypatch):
    """Con RAG_AGENTIC_HITL=true (settings) el bucle también pausa."""

    from rag_agent_tool.agent import agentic as agentic_mod

    class FakeSettings:
        agentic_hitl = True
        agentic_max_steps = 2

    monkeypatch.setattr(agentic_mod, "get_settings", lambda: FakeSettings())
    result = rag_answer_agentic(
        "¿transporte?",
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        max_steps=2,
    )
    assert result["pending_approval"] is True
    assert result["answer"] is None


def test_resume_without_decision_raises():
    import pytest

    result = pause()
    with pytest.raises(ValueError):
        resume_agentic(result["pending"])


def test_api_answer_with_hitl(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import app

    captured: dict = {}

    def fake_agentic(question, *, top_k=None, source=None, history=None, session_id=None, hitl=None):
        captured["hitl"] = hitl
        return {"pending_approval": True, "answer": None, "question": question}

    monkeypatch.setattr("api.app.rag_answer_agentic", fake_agentic)

    with TestClient(app) as client:
        response = client.post(
            "/answer", json={"question": "q", "agentic": True, "hitl": True}
        )
    assert response.status_code == 200
    assert captured["hitl"] is True
    assert response.json()["pending_approval"] is True


def test_api_answer_resume(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import app

    captured: dict = {}

    def fake_resume(pending, decision=None, **kwargs):
        captured["pending"] = pending
        captured["decision"] = decision
        return {"answer": decision.edited_answer or "ok", "approved": decision.approved}

    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic.resume_agentic", fake_resume
    )

    with TestClient(app) as client:
        response = client.post(
            "/answer/resume",
            json={
                "pending": {"action": "answer", "question": "q"},
                "approved": True,
                "edited_answer": "Mi respuesta",
            },
        )
    assert response.status_code == 200
    assert response.json()["answer"] == "Mi respuesta"
    assert captured["decision"].edited_answer == "Mi respuesta"
    assert captured["decision"].approved is True