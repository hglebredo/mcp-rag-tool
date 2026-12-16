"""Cliente OpenAI-compatible compartido (OpenAI, OpenRouter, Groq, Azure, Ollama...)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from openai import OpenAI, OpenAIError

from config.settings import get_settings
from rag_agent_tool.observability.metrics import (
    record_circuit_breaker,
    record_estimated_cost,
    record_tokens,
)
from rag_agent_tool.utils.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
)
from rag_agent_tool.utils.retry import with_retry
from rag_agent_tool.utils.tokens import count_tokens

# Cliente reutilizado por configuración. chat y embeddings pueden tener URLs,
# keys y timeouts distintos, así que el cache se clavea por la firma completa
# (no por un único cliente global).
_CLIENT_CACHE: dict[tuple[str, str, float, bool], OpenAI] = {}

# Circuit breakers por subsistema (chat / embeddings). Umbral y timeout se
# leen de RAG_LLM_MAX_RETRIES y RAG_RETRY_BACKOFF_SECONDS para que el
# operador pueda tuneoarlos desde el entorno sin tocar el código.
_CB_FAILURE_THRESHOLD = None  # type: ignore[assignment]
_CB_RECOVERY_TIMEOUT = None  # type: ignore[assignment]
_breaker_chat: CircuitBreaker | None = None
_breaker_embed: CircuitBreaker | None = None


def _get_breaker(for_embeddings: bool = False) -> CircuitBreaker:
    """Devuelve (y crea si es necesario) el circuit breaker del subsistema."""
    global _breaker_chat, _breaker_embed, _CB_FAILURE_THRESHOLD, _CB_RECOVERY_TIMEOUT
    settings = get_settings()
    threshold = settings.llm_max_retries + 2
    timeout = float(settings.retry_backoff_seconds) * 60.0  # p.. 0.5s -> 30s
    if _CB_FAILURE_THRESHOLD != threshold or _CB_RECOVERY_TIMEOUT != timeout:
        _CB_FAILURE_THRESHOLD = threshold
        _CB_RECOVERY_TIMEOUT = timeout
        _breaker_chat = CircuitBreaker(
            failure_threshold=threshold,
            recovery_timeout=timeout,
            expected_exception=OpenAIError,
            on_transition=_on_breaker_transition,
        )
        _breaker_embed = CircuitBreaker(
            failure_threshold=threshold,
            recovery_timeout=timeout,
            expected_exception=OpenAIError,
            on_transition=_on_breaker_transition,
        )
    return _breaker_embed if for_embeddings else _breaker_chat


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
    breaker = _get_breaker(for_embeddings=True)

    def _embed_batch(batch: list[str]) -> list[list[float]]:
        def _call() -> list[list[float]]:
            resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            return [item.embedding for item in resp.data]

        def _protected() -> list[list[float]]:
            return with_retry(
                _call,
                max_retries=settings.llm_max_retries,
                backoff_seconds=settings.retry_backoff_seconds,
            )

        return breaker.call(_protected)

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
    breaker = _get_breaker(for_embeddings=False)

    def _call() -> str:
        resp = client.chat.completions.create(
            model=model or settings.llm_model,
            messages=messages,
            temperature=(settings.llm_temperature if temperature is None else temperature),
            max_tokens=settings.llm_max_tokens,
        )
        content = resp.choices[0].message.content
        return content or ""

    def _protected() -> str:
        return with_retry(
            _call,
            max_retries=settings.llm_max_retries,
            backoff_seconds=settings.retry_backoff_seconds,
        )

    return breaker.call(_protected)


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
        raise ValueError("chat transport is required: pasa un callable `chat` para juzgar")
    return parse_json_object(chat(prompt))


# Coste estimado por 1.000 tokens (aprox. gpt-4o-mini, ajusta al proveedor real).
_COST_PER_1K_INPUT_USD = 0.00015
_COST_PER_1K_OUTPUT_USD = 0.00060


class LLMClient:
    """Cliente LLM con circuit breaker, retries y métricas de negocio.

    Envuelve ``get_llm_client`` y ``chat_completion`` añadiendo:

    * **Circuit breaker**: tras ``RAG_LLM_CB_FAILURE_THRESHOLD`` fallos
      consecutivos se abre y rechaza llamadas durante
      ``RAG_LLM_CB_RECOVERY_TIMEOUT`` segundos.
    * **Métricas**: registra ``rag_llm_tokens_total``,
      ``rag_llm_estimated_cost_usd_total`` y transiciones de estado en
      ``rag_circuit_breaker_state_total``.
    * **Envoltura de errores**: errores inesperados del proveedor se envuelven
      en ``OpenAIError`` para que el sistema atrape una sola familia de
      excepciones.
    """

    def __init__(
        self,
        *,
        for_embeddings: bool = False,
        component: str = "llm",
        failure_threshold: int | None = None,
        recovery_timeout: float | None = None,
    ) -> None:
        self.for_embeddings = for_embeddings
        self.component = component
        settings = get_settings()
        self.failure_threshold = (
            failure_threshold if failure_threshold is not None else settings.llm_max_retries + 2
        )
        self.recovery_timeout = recovery_timeout if recovery_timeout is not None else 30.0
        self._breaker = CircuitBreaker(
            failure_threshold=self.failure_threshold,
            recovery_timeout=self.recovery_timeout,
            expected_exception=OpenAIError,
            on_transition=_on_breaker_transition,
        )

    def call(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Completa un chat protegida por el circuit breaker.

        Returns el texto de la respuesta. Lanza ``OpenAIError`` si el
        proveedor falla o el circuit breaker está abierto.
        """
        settings = get_settings()
        input_tokens = count_tokens("\n".join(m.get("content", "") for m in messages))

        def _invoke() -> str:
            return chat_completion(
                messages,
                model=model or settings.llm_model,
                temperature=(settings.llm_temperature if temperature is None else temperature),
            )

        try:
            text = self._breaker.call(_invoke)
        except CircuitBreakerError as exc:
            record_degraded(self.component)
            raise OpenAIError(f"Circuit breaker abierto: {exc}") from exc
        except OpenAIError:
            raise
        except Exception as exc:
            record_degraded(self.component)
            raise OpenAIError(f"Error inesperado del proveedor LLM: {exc}") from exc

        output_tokens = count_tokens(text)
        total_tokens = input_tokens + output_tokens
        record_tokens(self.component, total_tokens)
        estimated_usd = (
            input_tokens * _COST_PER_1K_INPUT_USD / 1000.0
            + output_tokens * _COST_PER_1K_OUTPUT_USD / 1000.0
        )
        record_estimated_cost(self.component, estimated_usd)
        return text


def _on_breaker_transition(state: CircuitState) -> None:
    record_circuit_breaker(state.value)


def record_degraded(component: str) -> None:
    """Registra una respuesta degradada (uso interno de LLMClient)."""
    from rag_agent_tool.observability.metrics import DEGRADED_RESPONSES

    DEGRADED_RESPONSES.labels(component=component).inc()


__all__ = [
    "CircuitBreaker",
    "CircuitBreakerError",
    "CircuitState",
    "LLMClient",
    "chat_completion",
    "chat_json",
    "embed_texts",
    "get_llm_client",
    "parse_json_object",
]
