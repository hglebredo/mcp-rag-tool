"""Reintentos con backoff exponencial para errores transitorios."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

TRANSIENT_MARKERS = ("429", "rate limit", "timeout", "temporarily", "503", "502", "500")


def is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int,
    backoff_seconds: float,
) -> T:
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - boundary for retryable calls
            last = exc
            if not is_transient(exc) or attempt >= max_retries:
                raise
            sleep_for = backoff_seconds * (2**attempt) + random.uniform(
                0, backoff_seconds
            )
            time.sleep(sleep_for)
    assert last is not None
    raise last


async def with_retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    backoff_seconds: float,
) -> T:
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if not is_transient(exc) or attempt >= max_retries:
                raise
            sleep_for = backoff_seconds * (2**attempt) + random.uniform(
                0, backoff_seconds
            )
            await asyncio.sleep(sleep_for)
    assert last is not None
    raise last
