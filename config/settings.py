"""Configuración única del sistema, leída desde `.env` o el entorno.

No hay valores de negocio hardcodeados en el resto del código: todo lo que
puede cambiar entre despliegues se expone aquí como variable `RAG_*`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Modelos y proveedores
    llm_model: str = Field(default="gpt-4o-mini", validation_alias="RAG_LLM_MODEL")
    llm_base_url: str | None = Field(default=None, validation_alias="RAG_LLM_BASE_URL")
    llm_api_key: str | None = Field(default=None, validation_alias="RAG_LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, validation_alias="RAG_LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, validation_alias="RAG_LLM_MAX_TOKENS")
    embedding_model: str = Field(
        default="text-embedding-3-small", validation_alias="RAG_EMBEDDING_MODEL"
    )
    embedding_dim: int = Field(
        default=1536,
        validation_alias=AliasChoices("RAG_EMBEDDING_DIMENSION", "RAG_EMBEDDING_DIM"),
    )
    embedding_batch_size: int = Field(
        default=64, validation_alias="RAG_EMBEDDING_BATCH_SIZE"
    )
    embedding_base_url: str | None = Field(
        default=None, validation_alias="RAG_EMBEDDING_BASE_URL"
    )
    embedding_api_key: str | None = Field(
        default=None, validation_alias="RAG_EMBEDDING_API_KEY"
    )
    judge_model: str = Field(default="gpt-4o-mini", validation_alias="RAG_JUDGE_MODEL")

    # Almacenamiento
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/rag",
        validation_alias="RAG_DATABASE_URL",
    )
    collection_name: str = Field(default="default", validation_alias="RAG_COLLECTION_NAME")
    sources_dir: str = Field(default="data/sources", validation_alias="RAG_SOURCES_DIR")

    # Neo4j / GraphRAG
    neo4j_uri: str = Field(
        default="bolt://localhost:7687",
        validation_alias="NEO4J_URI",
    )
    neo4j_user: str = Field(default="neo4j", validation_alias="NEO4J_USER")
    neo4j_password: str = Field(default="password", validation_alias="NEO4J_PASSWORD")

    # Chunking y recuperación
    chunk_size: int = Field(default=1000, validation_alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, validation_alias="RAG_CHUNK_OVERLAP")
    default_top_k: int = Field(default=5, validation_alias="RAG_DEFAULT_TOP_K")
    max_top_k: int = Field(default=50, validation_alias="RAG_MAX_TOP_K")
    cache_enabled: bool = Field(default=True, validation_alias="RAG_CACHE_ENABLED")
    cache_ttl_seconds: int = Field(default=300, validation_alias="RAG_CACHE_TTL_SECONDS")
    min_score: float = Field(default=0.0, validation_alias="RAG_MIN_SCORE")
    max_context_tokens: int = Field(
        default=3000, validation_alias="RAG_MAX_CONTEXT_TOKENS"
    )

    # Reranking opcional
    rerank_enabled: bool = Field(default=False, validation_alias="RAG_RERANK_ENABLED")
    rerank_model: str = Field(default="gpt-4o-mini", validation_alias="RAG_RERANK_MODEL")
    rerank_top_k: int = Field(default=10, validation_alias="RAG_RERANK_TOP_K")
    rerank_threshold: float = Field(
        default=0.5, validation_alias="RAG_RERANK_THRESHOLD"
    )

    # Capacidades opcionales
    allow_web: bool = Field(default=False, validation_alias="RAG_ALLOW_WEB")
    allow_scraping: bool = Field(default=False, validation_alias="RAG_ALLOW_SCRAPING")
    scrape_max_depth: int = Field(
        default=2,
        validation_alias=AliasChoices("RAG_SCRAPING_MAX_DEPTH", "RAG_SCRAPE_MAX_DEPTH"),
    )
    scrape_max_pages: int = Field(
        default=25,
        validation_alias=AliasChoices("RAG_SCRAPING_MAX_PAGES", "RAG_SCRAPE_MAX_PAGES"),
    )
    scrape_dir: str = Field(
        default="data/scraped",
        validation_alias=AliasChoices("RAG_SCRAPING_DIR", "RAG_SCRAPE_DIR"),
    )
    scraping_timeout_seconds: float = Field(
        default=30.0,
        validation_alias=AliasChoices(
            "RAG_SCRAPING_TIMEOUT", "RAG_SCRAPING_TIMEOUT_SECONDS"
        ),
    )
    scraping_user_agent: str = Field(
        default="mcp-rag-tool/1.0", validation_alias="RAG_SCRAPING_USER_AGENT"
    )
    agentic_enabled: bool = Field(default=False, validation_alias="RAG_AGENTIC_ENABLED")
    agentic_max_steps: int = Field(default=2, validation_alias="RAG_AGENTIC_MAX_STEPS")
    agentic_hitl: bool = Field(default=False, validation_alias="RAG_AGENTIC_HITL")
    session_enabled: bool = Field(default=False, validation_alias="RAG_SESSION_ENABLED")
    session_max_turns: int = Field(
        default=50, validation_alias="RAG_SESSION_MAX_TURNS"
    )

    # Resiliencia y observabilidad
    request_timeout_seconds: float = Field(
        default=30.0, validation_alias="RAG_REQUEST_TIMEOUT_SECONDS"
    )
    llm_max_retries: int = Field(default=3, validation_alias="RAG_LLM_MAX_RETRIES")
    retry_backoff_seconds: float = Field(
        default=0.5, validation_alias="RAG_RETRY_BACKOFF_SECONDS"
    )
    llm_timeout_seconds: float = Field(
        default=120.0, validation_alias="RAG_LLM_TIMEOUT_SECONDS"
    )
    embedding_timeout_seconds: float = Field(
        default=60.0, validation_alias="RAG_EMBEDDING_TIMEOUT_SECONDS"
    )
    log_format: Literal["json", "text"] = Field(
        default="json", validation_alias="RAG_LOG_FORMAT"
    )
    log_level: str = Field(default="INFO", validation_alias="RAG_LOG_LEVEL")
    log_async: bool = Field(default=False, validation_alias="RAG_LOG_ASYNC")
    log_file: str | None = Field(default=None, validation_alias="RAG_LOG_FILE")
    log_max_bytes: int = Field(
        default=10 * 1024 * 1024, validation_alias="RAG_LOG_MAX_BYTES"
    )
    log_backup_count: int = Field(
        default=5, validation_alias="RAG_LOG_BACKUP_COUNT"
    )
    metrics_enabled: bool = Field(default=True, validation_alias="RAG_METRICS_ENABLED")

    # Transporte del servidor MCP
    mcp_transport: Literal["stdio", "sse", "streamable-http"] = Field(
        default="stdio", validation_alias="MCP_TRANSPORT"
    )

    # API key para protección de endpoints (opcional)
    api_key: str | None = Field(
        default=None, validation_alias="RAG_API_KEY"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# ── Accesos por subsistema (seams) ──────────────────────────────
# Cada uno devuelve la misma instancia cached, pero el contrato usado
# es más estrecho, lo que reduce el fan-out directo de get_settings().

def retrieval_cfg() -> Settings:
    """Configuración con solo ajustes de recuperación (cache, chunk, score)."""
    return get_settings()


def llm_cfg() -> Settings:
    """Configuración con solo ajustes LLM (modelo, temperatura, tokens)."""
    return get_settings()


def cache_cfg() -> Settings:
    """Configuración con solo ajustes de caché (enabled, TTL)."""
    return get_settings()


def session_cfg() -> Settings:
    """Configuración con solo ajustes de sesión (enabled, max_turns)."""
    return get_settings()


def api_cfg() -> Settings:
    """Configuración con ajustes de API y transporte."""
    return get_settings()


def metrics_cfg() -> Settings:
    """Configuración con ajustes de métricas y logging."""
    return get_settings()


def reset_settings() -> None:
    """Utilidad para tests: fuerza la lectura completa del entorno."""
    get_settings.cache_clear()


def get_api_key() -> str | None:
    """Devuelve la API key configurada en Settings (o None)."""
    return get_settings().api_key
