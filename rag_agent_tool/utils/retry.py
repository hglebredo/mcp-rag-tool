"""Reintentos con backoff exponencial para errores transitorios."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

TRANSIENT_MARKERS = ("429", "rate limit", "timeout", "temporarily", "503", "502", "500")

# Tipos de excepción que siempre se consideran transitorios (por clase, no por mensaje).
TRANSIENT_EXCEPTION_TYPES: tuple[type[Exception], ...] = ()

try:  # openai opcional en tiempo de importación ligera
    from openai import APIConnectionError, APIStatusError, RateLimitError

    TRANSIENT_EXCEPTION_TYPES = (
        RateLimitError,
        APIConnectionError,
        APIStatusError,
    )
except Exception:  # pragma: no cover - openai siempre está instalado en este proyecto
    pass


def is_transient(exc: Exception) -> bool:
    """Decide si una excepción merece reintento.

    Se cumple si:
    - es instancia de un tipo conocido como transitorio (RateLimitError, APIConnectionError, etc.);
    - o su cadena de texto contiene marcadores transitorios (429, 503, timeout…).
    """
    if isinstance(exc, TRANSIENT_EXCEPTION_TYPES):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int,
    backoff_seconds: float,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Ejecuta ``fn`` reintentando hasta ``max_retries`` veces fallos transitorios.

    Args:
        fn: llamada sin argumentos que devuelve ``T``.
        max_retries: número máximo de reintentos (el intento inicial no cuenta).
        backoff_seconds: base para el backoff exponencial con jitter.
        retryable_exceptions: tupla de tipos de excepción que se reintentan.
            Por defecto se reintentan todas; pasa un subconjunto para ser más estricto.
    """
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except retryable_exceptions as exc:  # noqa: BLE001 - boundary for retryable calls
            last = exc
            if not is_transient(exc) or attempt >= max_retries:
                raise
            sleep_for = backoff_seconds * (2**attempt) + random.uniform(
                0, backoff_seconds
            )
            time.sleep(sleep_for)
        except Exception as exc:  # noqa: BLE001 - no reintentable, se propaga tal cual
            raise
    assert last is not None
    raise last


async def with_retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    backoff_seconds: float,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Versión asíncrona de :func:`with_retry`."""
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except retryable_exceptions as exc:  # noqa: BLE001
            last = exc
            if not is_transient(exc) or attempt >= max_retries:
                raise
            sleep_for = backoff_seconds * (2**attempt) + random.uniform(
                0, backoff_seconds
            )
            await asyncio.sleep(sleep_for)
        except Exception as exc:  # noqa: BLE001
            raise
    assert last is not None
    raise last
