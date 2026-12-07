"""Cliente OpenAI-compatible compartido (OpenAI, OpenRouter, Groq, Azure, Ollama...)."""

from __future__ import annotations

import json
from typing import Any, Callable

from openai import OpenAI

from config.settings import get_settings
from rag_agent_tool.utils.retry import with_retry


def get_llm_client(*, for_embeddings: bool = False) -> OpenAI:
    settings = get_settings()
    if for_embeddings:
        base_url = settings.embedding_base_url or settings.llm_base_url
        api_key = settings.embedding_api_key or settings.llm_api_key or "ollama"
        timeout = settings.embedding_timeout_seconds
    else:
        base_url = settings.llm_base_url
        api_key = settings.llm_api_key or "ollama"
        timeout = settings.llm_timeout_seconds
    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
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
            max_retries=settings.llm_max_retries,
            backoff_seconds=settings.retry_backoff_seconds,
        )

    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        embeddings.extend(_embed_batch(texts[start : start + batch_size]))
    return embeddings


def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    """Completa un chat; ``temperature`` anula ``RAG_LLM_TEMPERATURE`` si se indica."""
    settings = get_settings()
    client = get_llm_client()

    def _call() -> str:
        resp = client.chat.completions.create(
            model=model or settings.llm_model,
            messages=messages,
            temperature=(
                settings.llm_temperature if temperature is None else temperature
            ),
            max_tokens=settings.llm_max_tokens,
        )
        content = resp.choices[0].message.content
        return content or ""

    return with_retry(
        _call,
        max_retries=settings.llm_max_retries,
        backoff_seconds=settings.retry_backoff_seconds,
    )


ChatFn = Callable[[str], str]


def parse_json_object(raw: str) -> dict:
    """Extrae el primer objeto JSON de una respuesta del modelo."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise ValueError(f"El modelo no devolvió JSON válido: {raw[:200]!r}") from None


def chat_json(
    prompt: str,
    *,
    model: str | None = None,
    chat: ChatFn | None = None,
    component: str = "llm",
) -> dict:
    """Pedir una respuesta JSON, usando ``chat`` como transporte si se inyecta."""
    if chat is not None:
        return parse_json_object(chat(prompt))
    # El juez usa RAG_JUDGE_MODEL por defecto.
    raw = chat_completion(
        [{"role": "user", "content": prompt}],
        model=model or get_settings().judge_model,
    )
    return parse_json_object(raw)
