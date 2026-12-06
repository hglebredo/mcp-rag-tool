"""US011: usar la API REST (los 12 endpoints)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app


def test_us011_all_twelve_endpoints_respond(monkeypatch):
    """Los 12 endpoints del contrato responden correctamente."""
    monkeypatch.setattr(
        "rag_agent_tool.agent.tools.rag_status", lambda: {"status": "ok"}
    )
    monkeypatch.setattr("api.app._db_available", lambda: True)
    monkeypatch.setattr("api.app._llm_available", lambda: True)
    monkeypatch.setattr("api.app.ingest", lambda **kwargs: {"ok": True})
    monkeypatch.setattr("api.app.scrape", lambda **kwargs: {"ok": True})
    monkeypatch.setattr(
        "api.app.retrieve", lambda query, top_k=None, source=None: [{"id": 1}]
    )
    monkeypatch.setattr("api.app.converse", lambda **kwargs: {"ok": True})
    monkeypatch.setattr("api.app.rag_answer_agentic", lambda **kwargs: {"ok": True})
    monkeypatch.setattr(
        "rag_agent_tool.agent.agentic.resume_agentic",
        lambda pending, decision=None: {"ok": True},
    )
    monkeypatch.setattr("api.app.cache_stats", lambda: {"entries": 0, "total_hits": 0})
    monkeypatch.setattr(
        "api.app.session_stats", lambda: {"active_sessions": 0, "total_turns": 0}
    )
    monkeypatch.setattr(
        "rag_agent_tool.evaluation.metrics.evaluate_question",
        lambda question, **kwargs: {"answer": "", "sources": [], "metrics": {}},
    )

    checks = [
        ("get", "/health", None),
        ("get", "/metrics", None),
        ("get", "/sources", None),
        ("post", "/retrieve", {"query": "q"}),
        ("post", "/answer", {"question": "q"}),
        ("post", "/answer", {"question": "q", "agentic": True}),
        ("post", "/answer/resume", {"pending": {}, "approved": True}),
        ("get", "/cache/stats", None),
        ("get", "/tools", None),
        ("get", "/sessions", None),
        ("post", "/ingest", {"source": "x"}),
        ("post", "/scrape", {"url": "https://example.com"}),
        ("post", "/evaluate", {"question": "q"}),
    ]

    with TestClient(app) as client:
        for method, path, payload in checks:
            if payload is not None:
                response = client.request(method, path, json=payload)
            else:
                response = client.request(method, path)
            assert response.status_code == 200, (
                path,
                response.status_code,
                response.text,
            )


def test_us011_error_cases(monkeypatch):
    def not_found(**kwargs):
        raise FileNotFoundError("no existe")

    def forbidden(**kwargs):
        raise PermissionError("scrape deshabilitado")

    monkeypatch.setattr("api.app.ingest", not_found)
    monkeypatch.setattr("api.app.scrape", forbidden)
    with TestClient(app) as client:
        response = client.post("/ingest", json={"source": "x.pdf"})
        assert response.status_code == 404
        response = client.post("/scrape", json={"url": "https://example.com"})
        assert response.status_code == 403
