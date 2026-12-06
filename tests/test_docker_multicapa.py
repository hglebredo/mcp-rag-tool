"""Dockerfile único multi-capa + docker-compose (pgvector + 5 capas)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DB_URL = "postgresql+psycopg://rag:rag@pgvector:5432/rag"
SERVICES = {
    "pgvector",
    "rag-api",
    "rag-agent",
    "rag-retrieval",
    "rag-ingest",
    "rag-generation",
}
APP_SERVICES = {"rag-api", "rag-agent", "rag-retrieval", "rag-ingest", "rag-generation"}


def test_dockerfile_is_python_312_slim():
    text = (ROOT / "Dockerfile").read_text()
    assert "FROM python:3.12-slim" in text
    assert "requirements.txt" in text


def test_docker_compose_defines_all_services():
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = data["services"]
    assert SERVICES <= set(services)


def test_docker_compose_services_use_env_file_and_database_url():
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name in APP_SERVICES:
        service = data["services"][name]
        assert service["env_file"] == ".env"
        assert service["environment"]["RAG_DATABASE_URL"] == DB_URL


def test_docker_compose_ports():
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = data["services"]
    ports = " ".join(str(p) for p in services["pgvector"]["ports"])
    assert "5432" in ports
    api_ports = " ".join(str(p) for p in services["rag-api"]["ports"])
    assert "8000" in api_ports


def test_env_files_use_pgvector_database_url():
    for name in (".env", ".env.example"):
        text = (ROOT / name).read_text()
        assert f"RAG_DATABASE_URL={DB_URL}" in text
