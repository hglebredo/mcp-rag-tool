"""P1: endpoint /logs (lectura por `lines`, validado) y DELETE /cache (purga)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app


def test_logs_endpoint_returns_last_lines(tmp_path, settings_env, monkeypatch):
    settings_env(RAG_LOG_FILE=str(tmp_path / "rag.log"))
    log_file = tmp_path / "rag.log"
    with log_file.open("w", encoding="utf-8") as f:
        for i in range(5):
            f.write('{"ts": "x", "msg": "line-%d"}\n' % i)

    with TestClient(app) as client:
        response = client.get("/logs")
    assert response.status_code == 200
    body = response.json()
    assert body["file"] == str(log_file)
    assert body["count"] == 5
    assert len(body["lines"]) == 5


def test_logs_endpoint_limits_lines(tmp_path, settings_env):
    settings_env(RAG_LOG_FILE=str(tmp_path / "rag.log"))
    log_file = tmp_path / "rag.log"
    with log_file.open("w", encoding="utf-8") as f:
        for i in range(10):
            f.write(f"line-{i}\n")

    with TestClient(app) as client:
        response = client.get("/logs", params={"lines": 2})
    body = response.json()
    assert body["count"] == 2
    assert body["lines"] == [{"raw": "line-8"}, {"raw": "line-9"}]


def test_logs_endpoint_without_log_file():
    with TestClient(app) as client:
        response = client.get("/logs")
    assert response.status_code == 200
    assert response.json() == {"file": None, "lines": [], "count": 0}


def test_logs_endpoint_rejects_invalid_lines():
    with TestClient(app) as client:
        assert client.get("/logs", params={"lines": 0}).status_code == 422
        assert client.get("/logs", params={"lines": 5000}).status_code == 422


def test_delete_cache_endpoint_purges_all(monkeypatch):
    captured: dict = {}

    def fake_purge(prefix=None):
        captured["prefix"] = prefix
        return 3

    monkeypatch.setattr("api.app.cache_purge", fake_purge)
    with TestClient(app) as client:
        response = client.request("DELETE", "/cache")
    assert response.status_code == 200
    assert response.json() == {"deleted": 3, "prefix": None}
    assert captured["prefix"] is None


def test_delete_cache_endpoint_with_prefix(monkeypatch):
    def fake_purge(prefix=None):
        return 1

    monkeypatch.setattr("api.app.cache_purge", fake_purge)
    with TestClient(app) as client:
        response = client.request("DELETE", "/cache", params={"prefix": "gen:"})
    assert response.status_code == 200
    assert response.json() == {"deleted": 1, "prefix": "gen:"}
