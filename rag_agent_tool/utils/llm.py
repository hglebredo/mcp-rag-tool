"""Cliente OpenAI-compatible compartido (OpenAI, OpenRouter, Groq, Azure, Ollama...)."""

from __future__ import annotations

import json
from typing import Any, Callable

from openai import OpenAI

from config.settings import get_settings
from rag_agent_tool.utils.retry import with_retry


# Cliente reutilizado por configuración. chat y embeddings pueden tener URLs,
# keys y timeouts distintos, así que el cache se clavea por la firma completa
# (no por un único cliente global).
_CLIENT_CACHE: dict[tuple[str, str, float, bool], OpenAI] = {}


def _client_cache_key(for_embeddings: bool) -> tuple[str, str, float, bool]:
    settings = get_settings()
    if for_embeddings:
        base_url = settings.embedding_base_url or settings.llm_base_url
        api_key = settings.embedding_api_key or settings.llm_api_key or "ollama"
        timeout = settings.embedding_timeout_seconds
    else:
        base_url = settings.llm_base_url
        api_key = settings.llm_api_key or "ollama"
        timeout = settings.llm_timeout_seconds
    return (base_url or "", api_key or "", timeout, for_embeddings)


def get_llm_client(*, for_embeddings: bool = False) -> OpenAI:
    """Devuelve un cliente OpenAI reutilizado para una configuración dada.

    Un cliente se crea por combinación de configuración y se reutiliza entre
    llamadas (evita reconstruirlo en cada embed/chat), pero chat y embeddings
    siguen teniendo sus propios clientes cuando sus parámetros difieren.
    """
    settings = get_settings()
    key = _client_cache_key(for_embeddings)
    cached = _CLIENT_CACHE.get(key)
    if cached is None:
        base_url = key[0]
        api_key = key[1]
        timeout = key[2]
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        cached = OpenAI(**kwargs)
        _CLIENT_CACHE[key] = cached
    return cached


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
    chat: ChatFn | None = None,
    component: str = "llm",
) -> dict:
    """Extrae un objeto JSON de la respuesta del juez.

    El transporte ``chat`` es obligatorio: sin él no hay forma de juzgar
    sin llamar al LLM real, así que se lanza ``ValueError`` en lugar de
    intentar una llamada de red implícita.
    """
    if chat is None:
        raise ValueError(
            "chat transport is required: pasa un callable `chat` para juzgar"
        )
    return parse_json_object(chat(prompt))
