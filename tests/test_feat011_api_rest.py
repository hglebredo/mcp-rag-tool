"""FEAT011: API REST con los 12 endpoints del contrato."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr("api.app._db_available", lambda: True)
    monkeypatch.setattr("api.app._llm_available", lambda: True)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": {"connected": True},
        "llm": {"available": True},
    }


def test_health_endpoint_degraded(monkeypatch):
    monkeypatch.setattr("api.app._db_available", lambda: False)
    monkeypatch.setattr("api.app._llm_available", lambda: True)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503


def test_status_endpoint(monkeypatch):
    monkeypatch.setattr(
        "rag_agent_tool.agent.tools.rag_status", lambda: {"status": "ok"}
    )
    with TestClient(app) as client:
        response = client.get("/status")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_sources_endpoint():
    with TestClient(app) as client:
        response = client.get("/sources")
    assert response.status_code == 200
    body = response.json()
    assert "supported_formats" in body


def test_retrieve_endpoint(monkeypatch):
    monkeypatch.setattr(
        "api.app.retrieve", lambda query, top_k=None, source=None: [{"id": 1}]
    )
    with TestClient(app) as client:
        response = client.post("/retrieve", json={"query": "q"})
    assert response.status_code == 200
    assert response.json()["chunks"] == [{"id": 1}]


def test_answer_endpoint(monkeypatch):
    monkeypatch.setattr(
        "api.app.converse", lambda question, **kwargs: {"question": question}
    )
    with TestClient(app) as client:
        response = client.post("/answer", json={"question": "q"})
    assert response.status_code == 200
    assert response.json()["question"] == "q"


def test_answer_endpoint_agentic(monkeypatch):
    monkeypatch.setattr(
        "api.app.rag_answer_agentic", lambda question, **kwargs: {"question": question}
    )
    with TestClient(app) as client:
        response = client.post("/answer", json={"question": "q", "agentic": True})
    assert response.status_code == 200


def test_answer_resume_endpoint(monkeypatch):
    seen: dict = {}

    def fake_resume(pending, decision=None, **kwargs):
        seen["pending"] = pending
        seen["decision"] = decision
        return {"answer": "ok"}

    monkeypatch.setattr("rag_agent_tool.agent.agentic.resume_agentic", fake_resume)
    with TestClient(app) as client:
        response = client.post(
            "/answer/resume",
            json={
                "pending": {"action": "answer"},
                "approved": True,
                "edited_answer": "x",
            },
        )
    assert response.status_code == 200
    assert response.json()["answer"] == "ok"
    assert seen["decision"].edited_answer == "x"


def test_cache_stats_endpoint(monkeypatch):
    monkeypatch.setattr("api.app.cache_stats", lambda: {"entries": 2, "total_hits": 5})
    with TestClient(app) as client:
        response = client.get("/cache/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["entries"] == 2
    assert body["total_hits"] == 5
    assert body["enabled"] is True
    assert body["ttl_seconds"] == 300


def test_sessions_endpoint_global(monkeypatch):
    monkeypatch.setattr(
        "api.app.session_stats", lambda: {"active_sessions": 1, "total_turns": 2}
    )
    with TestClient(app) as client:
        response = client.get("/sessions")
    assert response.status_code == 200
    assert response.json() == {"active_sessions": 1, "total_turns": 2}


def test_sessions_endpoint_with_session_id(monkeypatch):
    monkeypatch.setattr(
        "api.app.session_get",
        lambda session_id: (
            [{"role": "user", "content": "hi"}] if session_id == "s1" else None
        ),
    )
    with TestClient(app) as client:
        response = client.get("/sessions", params={"session_id": "s1"})
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "s1",
        "active": True,
        "turns": [{"role": "user", "content": "hi"}],
    }


def test_ingest_endpoint(monkeypatch):
    monkeypatch.setattr(
        "api.app.ingest", lambda source: {"source": source, "chunks": 1}
    )
    with TestClient(app) as client:
        response = client.post("/ingest", json={"source": "manual.pdf"})
    assert response.status_code == 200
    assert response.json()["source"] == "manual.pdf"


def test_scrape_endpoint(monkeypatch):
    monkeypatch.setattr("api.app.scrape", lambda url, **kwargs: {"url": url})
    with TestClient(app) as client:
        response = client.post(
            "/scrape", json={"url": "https://example.com", "max_depth": 1}
        )
    assert response.status_code == 200


def test_evaluate_endpoint(monkeypatch):
    monkeypatch.setattr(
        "rag_agent_tool.evaluation.metrics.evaluate_question",
        lambda question, **kwargs: {"answer": "ok", "sources": [], "metrics": {}},
    )
    with TestClient(app) as client:
        response = client.post("/evaluate", json={"question": "q"})
    assert response.status_code == 200
    assert response.json()["answer"] == "ok"


def test_retrieve_endpoint_requires_query():
    with TestClient(app) as client:
        response = client.post("/retrieve", json={})
    assert response.status_code == 422
