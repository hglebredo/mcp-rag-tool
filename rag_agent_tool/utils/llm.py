"""Cliente OpenAI-compatible compartido (OpenAI, OpenRouter, Groq, Azure, Ollama...).

Ofrece dos niveles:

- Funciones de conveniencia ``get_llm_client``, ``chat_completion`` y
  ``embed_texts`` (mismo comportamiento que antes, con reintentos).
- Clase :class:`LLMClient` con circuit breaker, timeouts diferenciados y
  conversión de errores inesperados a ``OpenAIError`` para uso directo.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError, RateLimitError

from config.settings import get_settings
from rag_agent_tool.utils.retry import is_transient, with_retry

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitBreaker:
    """Circuit breaker simple con estados closed / open / half-open.

    Tras ``failure_threshold`` fallos consecutivos se abre durante
    ``recovery_timeout`` segundos, tras los cuales pasa a half-open y
    permite una sola prueba de recuperación.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._failures = 0
        self._state = "closed"
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "open" and self._opened_at is not None:
                if time.monotonic() - self._opened_at >= self.recovery_timeout:
                    self._state = "half-open"
            return self._state

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = "closed"
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._state != "open" and self._failures >= self.failure_threshold:
                self._state = "open"
                self._opened_at = time.monotonic()

    def allow_request(self) -> bool:
        return self.state != "open"


class LLMClient:
    """Cliente LLM con circuit breaker, reintentos y timeouts diferenciados.

    Se construye a partir de la configuración :func:`get_settings` y expone
    el cliente OpenAI subyacente mediante la propiedad ``.client``.
    """

    def __init__(self, *, for_embeddings: bool = False) -> None:
        self.settings = get_settings()
        self.for_embeddings = for_embeddings
        self._client: OpenAI | None = None
        self._circuit = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30.0,
        )

    def _build_client(self) -> OpenAI:
        settings = self.settings
        if self.for_embeddings:
            base_url = settings.embedding_base_url or settings.llm_base_url
            api_key = settings.embedding_api_key or settings.llm_api_key
            timeout = settings.embedding_timeout_seconds
        else:
            base_url = settings.llm_base_url
            api_key = settings.llm_api_key
            timeout = settings.llm_timeout_seconds

        if not api_key:
            logger.warning(
                "RAG_LLM_API_KEY no configurada; se usará 'ollama' por defecto. "
                "Esto puede fallar con proveedores que requieran autenticación."
            )
            api_key = "ollama"

        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def reset_client(self) -> None:
        """Fuerza la reconstrucción del cliente OpenAI en la próxima llamada."""
        self._client = None
        self._circuit = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30.0,
        )

    def call(
        self,
        fn: Callable[[], T],
        *,
        component: str = "llm",
        max_retries: int | None = None,
    ) -> T:
        """Ejecuta ``fn`` con circuit breaker y reintentos.

        Los errores de red / límite de tasa del proveedor se reintentan;
        cualquier otro error inesperado se envuelve en ``OpenAIError``.
        """
        if not self._circuit.allow_request():
            raise OpenAIError(
                "Circuit breaker abierto: el servicio LLM no está disponible temporalmente."
            )

        settings = self.settings
        retries = settings.llm_max_retries if max_retries is None else max_retries

        try:
            result = with_retry(
                fn,
                max_retries=retries,
                backoff_seconds=settings.retry_backoff_seconds,
            )
            self._circuit.record_success()
            return result
        except (RateLimitError, APIConnectionError, APIStatusError) as exc:
            self._circuit.record_failure()
            raise
        except OpenAIError:
            self._circuit.record_failure()
            raise
        except Exception as exc:  # noqa: BLE001 - frontera de llamada LLM
            self._circuit.record_failure()
            logger.error(
                "Error inesperado en llamada LLM (%s): %s",
                component,
                exc,
                exc_info=True,
            )
            raise OpenAIError(f"Error de LLM [{component}]: {exc}") from exc


def get_llm_client(*, for_embeddings: bool = False) -> OpenAI:
    """Devuelve el cliente OpenAI compartido (mantenido por compatibilidad).

    Se recomienda usar :class:`LLMClient` directamente para aprovechar el
    circuit breaker y el manejo de errores unificado.
    """
    return LLMClient(for_embeddings=for_embeddings).client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera embeddings por lotes (RAG_EMBEDDING_BATCH_SIZE) conservando el orden."""
    settings = get_settings()
    if not texts:
        return []
    client = get_llm_client(for_embeddings=True)

    def _embed_batch(batch: list[str]) -> list[list[float]]:
        def _call() -> list[list[float]]:
            resp = client.embeddings.create(
                model=settings.embedding_model, input=batch
            )
            return [item.embedding for item in resp.data]

        return with_retry(
            _call,
            max_retries=settings.llm_max_retries,
            backoff_seconds=settings.retry_backoff_seconds,
        )

    embeddings: list[list[float]] = []
    batch_size = max(1, settings.embedding_batch_size)
    for start in range(0, len(texts), batch_size):
        embeddings.extend(_embed_batch(texts[start : start + batch_size]))
    return embeddings


def chat_completion(messages: list[dict[str, str]], *, model: str | None = None) -> str:
    """Envía un chat al LLM y devuelve el texto de la primera elección."""
    settings = get_settings()
    client = get_llm_client()

    def _call() -> str:
        resp = client.chat.completions.create(
            model=model or settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature,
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
