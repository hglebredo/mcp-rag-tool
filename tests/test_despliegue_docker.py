"""Desplegar el sistema con Docker."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DB_URL = "postgresql+psycopg://rag:rag@pgvector:5432/rag"


def test_env_copy_contains_database_url_and_api_keys():
    """Copiar `.env.example` a `.env` con API key y `RAG_DATABASE_URL`."""
    env = (ROOT / ".env").read_text()
    assert f"RAG_DATABASE_URL={DB_URL}" in env
    assert "RAG_LLM_API_KEY=" in env
    assert "RAG_EMBEDDING_API_KEY=" in env


def test_docker_compose_up_build_stack():
    """`docker compose up --build` orquesta pgvector, API y las capas."""
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = data["services"]
    for name in (
        "pgvector",
        "rag-api",
        "rag-agent",
        "rag-retrieval",
        "rag-ingest",
        "rag-generation",
    ):
        assert name in services, name
    assert services["rag-api"]["ports"] == ["8000:8000"]
    assert "5432:5432" in services["pgvector"]["ports"]
