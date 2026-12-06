"""Configuración centralizada (env_prefix RAG_) y variables documentadas."""

from __future__ import annotations

from pathlib import Path

from config.settings import Settings

ROOT = Path(__file__).resolve().parents[1]

RAG_VARIABLES = (
    "MCP_TRANSPORT",
    "RAG_LLM_MODEL",
    "RAG_LLM_BASE_URL",
    "RAG_LLM_API_KEY",
    "RAG_LLM_TEMPERATURE",
    "RAG_LLM_MAX_TOKENS",
    "RAG_EMBEDDING_MODEL",
    "RAG_EMBEDDING_DIMENSION",
    "RAG_EMBEDDING_BATCH_SIZE",
    "RAG_EMBEDDING_BASE_URL",
    "RAG_EMBEDDING_API_KEY",
    "RAG_JUDGE_MODEL",
    "RAG_DATABASE_URL",
    "RAG_COLLECTION_NAME",
    "RAG_SOURCES_DIR",
    "RAG_CHUNK_SIZE",
    "RAG_CHUNK_OVERLAP",
    "RAG_DEFAULT_TOP_K",
    "RAG_MAX_TOP_K",
    "RAG_CACHE_ENABLED",
    "RAG_CACHE_TTL_SECONDS",
    "RAG_MIN_SCORE",
    "RAG_RERANK_ENABLED",
    "RAG_RERANK_MODEL",
    "RAG_RERANK_TOP_K",
    "RAG_RERANK_THRESHOLD",
    "RAG_ALLOW_WEB",
    "RAG_ALLOW_SCRAPING",
    "RAG_SCRAPING_MAX_DEPTH",
    "RAG_SCRAPING_MAX_PAGES",
    "RAG_SCRAPING_TIMEOUT",
    "RAG_SCRAPING_DIR",
    "RAG_SCRAPING_USER_AGENT",
    "RAG_AGENTIC_ENABLED",
    "RAG_AGENTIC_MAX_STEPS",
    "RAG_AGENTIC_HITL",
    "RAG_SESSION_ENABLED",
    "RAG_REQUEST_TIMEOUT_SECONDS",
    "RAG_LLM_MAX_RETRIES",
    "RAG_RETRY_BACKOFF_SECONDS",
    "RAG_LLM_TIMEOUT_SECONDS",
    "RAG_EMBEDDING_TIMEOUT_SECONDS",
    "RAG_LOG_FORMAT",
    "RAG_LOG_LEVEL",
    "RAG_METRICS_ENABLED",
)


def test_settings_model_config_uses_env_prefix():
    assert Settings.model_config["env_prefix"] == "RAG_"


def test_env_example_documents_all_rag_variables():
    text = (ROOT / ".env.example").read_text()
    for variable in RAG_VARIABLES:
        assert f"{variable}=" in text, variable


def test_settings_read_env_prefix_variables(settings_env):
    settings = settings_env(
        RAG_LLM_MODEL="llama3",
        RAG_LLM_BASE_URL="http://localhost:11434/v1",
        RAG_EMBEDDING_BASE_URL="http://localhost:11434/v1",
        RAG_LLM_API_KEY="key-llm",
        RAG_EMBEDDING_API_KEY="key-emb",
    )
    assert settings.llm_model == "llama3"
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.embedding_base_url == "http://localhost:11434/v1"
    assert settings.llm_api_key == "key-llm"
    assert settings.embedding_api_key == "key-emb"


def test_settings_keep_alias_variables(settings_env):
    """Los alias explícitos siguen aceptándose."""
    settings = settings_env(
        RAG_SCRAPE_MAX_DEPTH="5",
        RAG_SCRAPE_MAX_PAGES="7",
        RAG_EMBEDDING_DIM="768",
    )
    assert settings.scrape_max_depth == 5
    assert settings.scrape_max_pages == 7
    assert settings.embedding_dim == 768
