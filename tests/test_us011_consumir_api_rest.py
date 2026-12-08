"""US011: usar la API REST (los 16 endpoints del contrato)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app


def test_us011_all_endpoints_respond(monkeypatch):
    """Todos los endpoints del contrato REST responden correctamente.

    El contrato real de la API (api/app.py) tiene 16 rutas; el endpoint
    ``/answer`` se prueba en dos variantes (normal y ``agentic``).
    """
    monkeypatch.setattr("rag_agent_tool.agent.tools.rag_status", lambda: {"status": "ok"})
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
    monkeypatch.setattr(
        "api.app.cache_stats", lambda: {"entries": 0, "total_hits": 0}
    )
    monkeypatch.setattr(
        "api.app.session_stats", lambda: {"active_sessions": 0, "total_turns": 0}
    )
    monkeypatch.setattr(
        "rag_agent_tool.evaluation.metrics.evaluate_question",
        lambda question, **kwargs: {"answer": "", "sources": [], "metrics": {}},
    )
    monkeypatch.setattr("api.app.cache_purge", lambda prefix=None: 0)
    monkeypatch.setattr(
        "api.app.TOOL_FUNCTIONS",
        {"rag_status": lambda **kwargs: {"ok": True}},
    )

    with TestClient(app) as client:
        checks = [
            # Endpoints de estado y métricas.
            ("get", "/health", None),
            ("get", "/status", None),
            ("get", "/metrics", None),
            ("get", "/sources", None),
            ("get", "/logs", None),
            # Tools, recuperación y respuesta.
            ("get", "/tools", None),
            ("post", "/retrieve", {"query": "q"}),
            ("post", "/answer", {"question": "q"}),
            ("post", "/answer", {"question": "q", "agentic": True}),
            ("post", "/answer/resume", {"pending": {}, "approved": True}),
            # Ingesta, scraping, evaluación y gestión de caché.
            ("post", "/ingest", {"source": "x"}),
            ("post", "/scrape", {"url": "https://example.com"}),
            ("post", "/evaluate", {"question": "q"}),
            ("delete", "/cache", None),
            ("get", "/cache/stats", None),
            ("get", "/sessions", None),
            # Invocación de tool genérica.
            ("post", "/tools/rag_status/invoke", {"x": 1}),
        ]

        for method, path, payload in checks:
            if payload is not None:
                response = client.request(method, path, json=payload)
            else:
                response = client.request(method, path)
            assert response.status_code == 200, (path, response.status_code, response.text)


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