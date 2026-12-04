"""Cliente OpenAI-compatible compartido (OpenAI, OpenRouter, Groq, Azure, Ollama...)."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from config.settings import get_settings
from rag_agent_tool.utils.retry import with_retry


def get_llm_client(*, for_embeddings: bool = False) -> OpenAI:
    settings = get_settings()
    if for_embeddings:
        base_url = settings.embedding_base_url or settings.llm_base_url
        api_key = settings.embedding_api_key or settings.llm_api_key or "ollama"
    else:
        base_url = settings.llm_base_url
        api_key = settings.llm_api_key or "ollama"
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera embeddings por lotes (RAG_EMBEDDING_BATCH_SIZE) conservando el orden."""
    settings = get_settings()
    if not texts:
        return []
    client = get_llm_client(for_embeddings=True)
    batch_size = max(1, settings.embedding_batch_size)

    def _embed_batch(batch: list[str]) -> list[list[float]]:
        def _call() -> list[list[float]]:
            resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            return [item.embedding for item in resp.data]

        return with_retry(
            _call,
            max_retries=settings.max_retries,
            backoff_seconds=settings.retry_backoff_seconds,
        )

    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        embeddings.extend(_embed_batch(texts[start : start + batch_size]))
    return embeddings


def chat_completion(messages: list[dict[str, str]]) -> str:
    settings = get_settings()
    client = get_llm_client()

    def _call() -> str:
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        content = resp.choices[0].message.content
        return content or ""

    return with_retry(
        _call,
        max_retries=settings.max_retries,
        backoff_seconds=settings.retry_backoff_seconds,
    )
