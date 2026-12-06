"""Configurar el sistema mediante variables RAG_*."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_env_example_documents_providers_base_urls_and_api_keys():
    text = (ROOT / ".env.example").read_text()
    for variable in (
        "RAG_LLM_BASE_URL=",
        "RAG_EMBEDDING_BASE_URL=",
        "RAG_LLM_API_KEY=",
        "RAG_EMBEDDING_API_KEY=",
    ):
        assert variable in text, variable


def test_settings_read_provider_and_capability_variables(settings_env):
    settings = settings_env(
        RAG_LLM_BASE_URL="http://localhost:11434/v1",
        RAG_EMBEDDING_BASE_URL="http://localhost:11434/v1",
        RAG_LLM_API_KEY="key-llm",
        RAG_EMBEDDING_API_KEY="key-emb",
        RAG_CHUNK_SIZE="500",
        RAG_CACHE_ENABLED=True,
        RAG_AGENTIC_ENABLED=True,
        RAG_ALLOW_SCRAPING=True,
        RAG_SCRAPING_MAX_DEPTH="3",
    )
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.embedding_base_url == "http://localhost:11434/v1"
    assert settings.llm_api_key == "key-llm"
    assert settings.embedding_api_key == "key-emb"
    assert settings.chunk_size == 500
    assert settings.cache_enabled is True
    assert settings.agentic_enabled is True
    assert settings.allow_scraping is True
    assert settings.scrape_max_depth == 3
