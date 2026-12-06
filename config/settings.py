"""Configuración única del sistema, leída desde `.env` o el entorno.

No hay valores de negocio hardcodeados en el resto del código: todo lo que
puede cambiar entre despliegues se expone aquí como variable `RAG_*`
(vía `env_prefix="RAG_"`) o `MCP_TRANSPORT`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Prefijo `RAG_` para todas las variables, salvo `MCP_TRANSPORT`
    # (que se declara con su propio alias) y los alias explícitos de abajo.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        env_prefix="RAG_",
    )

    # Modelos y proveedores
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(
        default=1536,
        validation_alias=AliasChoices("RAG_EMBEDDING_DIMENSION", "RAG_EMBEDDING_DIM"),
    )
    embedding_batch_size: int = 64
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    judge_model: str = "gpt-4o-mini"

    # Almacenamiento
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag"
    collection_name: str = "default"
    sources_dir: str = "data/sources"

    # Chunking y recuperación
    chunk_size: int = 1000
    chunk_overlap: int = 150
    default_top_k: int = 5
    max_top_k: int = 50
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    min_score: float = 0.0

    # Reranking opcional
    rerank_enabled: bool = False
    rerank_model: str = "gpt-4o-mini"
    rerank_top_k: int = 10
    rerank_threshold: float = 0.5

    # Capacidades opcionales
    allow_web: bool = False
    allow_scraping: bool = False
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
    scraping_user_agent: str = "mcp-rag-tool/1.0"

    # Agente / sesión
    agentic_enabled: bool = False
    agentic_max_steps: int = 2
    agentic_hitl: bool = False
    session_enabled: bool = False

    # Resiliencia y observabilidad
    request_timeout_seconds: float = 30.0
    llm_max_retries: int = 3
    retry_backoff_seconds: float = 0.5
    llm_timeout_seconds: float = 120.0
    embedding_timeout_seconds: float = 60.0
    log_format: Literal["json", "text"] = "json"
    log_level: str = "INFO"
    metrics_enabled: bool = True

    # Transporte del servidor MCP (sin prefijo `RAG_`)
    mcp_transport: Literal["stdio", "sse", "streamable-http"] = Field(
        default="stdio", validation_alias="MCP_TRANSPORT"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    """Utilidad para tests: fuerza la lectura completa del entorno."""
    get_settings.cache_clear()
