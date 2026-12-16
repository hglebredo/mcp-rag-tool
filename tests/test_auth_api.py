"""Authentication tests for the MCP RAG Tool API."""

from fastapi.testclient import TestClient

from api.app import app


def test_auth_with_key_no_header_returns_401(monkeypatch):
    """With RAG_API_KEY configured, GET /tools without header should return 401."""
    monkeypatch.setenv("RAG_API_KEY", "secret")
    with TestClient(app) as client:
        response = client.get("/tools")
    assert response.status_code == 401


def test_auth_with_key_wrong_bearer_returns_401(monkeypatch):
    """With RAG_API_KEY configured, wrong Bearer token should return 401."""
    monkeypatch.setenv("RAG_API_KEY", "secret")
    with TestClient(app) as client:
        response = client.get("/tools", headers={"Authorization": "Bearer wrongkey"})
    assert response.status_code == 401


def test_auth_with_key_correct_bearer_returns_200(monkeypatch):
    """With RAG_API_KEY configured, correct Bearer token should return 200."""
    monkeypatch.setenv("RAG_API_KEY", "secret")
    with TestClient(app) as client:
        response = client.get("/tools", headers={"Authorization": "Bearer secret"})
    assert response.status_code == 200


def test_auth_health_with_key_no_header_returns_200(monkeypatch):
    """With RAG_API_KEY configured, GET /health without header should return 200 (public)."""
    monkeypatch.setenv("RAG_API_KEY", "secret")
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200


def test_auth_health_with_key_wrong_bearer_returns_200(monkeypatch):
    """With RAG_API_KEY configured, wrong Bearer on /health should return 200 (public)."""
    monkeypatch.setenv("RAG_API_KEY", "secret")
    with TestClient(app) as client:
        response = client.get("/health", headers={"Authorization": "Bearer wrongkey"})
    assert response.status_code == 200


def test_auth_no_key_all_open(monkeypatch):
    """Without RAG_API_KEY configured, all endpoints should be open (dev mode)."""
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    with TestClient(app) as client:
        # Public paths - these should always work
        response = client.get("/health")
        assert response.status_code == 200
        response = client.get("/metrics")
        assert response.status_code == 200
        # Protected paths should also work without key (dev mode)
        response = client.get("/tools")
        assert response.status_code == 200
