"""Circuit breaker con estados closed / open / half-open.

Estados:
* CLOSED: las llamadas pasan. Tras ``failure_threshold`` fallos consecutivos
  se abre.
* OPEN: se rechazan las llamadas con ``CircuitBreakerError`` durante
  ``recovery_timeout`` segundos.
* HALF_OPEN: se permite una única llamada de prueba. Si tiene éxito se cierra;
  si falla se vuelve a abrir.

Las transiciones de estado se notifican a través de ``on_transition`` para que
la capa de observabilidad las registre en ``rag_circuit_breaker_state_total``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import Enum
from typing import TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerError(Exception):
    """Se lanza cuando el circuit breaker está abierto y rechaza la llamada."""


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        expected_exception: type[Exception] | None = None,
        on_transition: Callable[[CircuitState], None] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold debe ser >= 1")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout debe ser >= 0")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception or Exception
        self._on_transition = on_transition

        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def failures(self) -> int:
        return self._failures

    def _notify(self, new_state: CircuitState) -> None:
        self._state = new_state
        if self._on_transition is not None:
            self._on_transition(new_state)

    def _is_allowed(self) -> bool:
        if self._state == CircuitState.CLOSED:
            return True
        if self._state == CircuitState.OPEN:
            if (
                self._opened_at is not None
                and time.monotonic() - self._opened_at >= self.recovery_timeout
            ):
                self._notify(CircuitState.HALF_OPEN)
                return True
            return False
        # HALF_OPEN: permite una única llamada de prueba.
        return True

    def call(self, fn: Callable[[], T]) -> T:
        """Ejecuta ``fn`` protegida por el circuit breaker."""
        if not self._is_allowed():
            self._notify(CircuitState.OPEN)
            raise CircuitBreakerError("Circuit breaker abierto")

        try:
            result = fn()
        except self.expected_exception:
            self._on_failure()
            raise
        except Exception:
            # Errores inesperados también cuentan como fallo y se dejan
            # propagar para que la capa superior los envuelva.
            self._on_failure()
            raise
        else:
            self._on_success()
            return result

    def _on_success(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._notify(CircuitState.CLOSED)
        self._failures = 0

    def _on_failure(self) -> None:
        self._failures += 1
        if self._state == CircuitState.HALF_OPEN:
            # En half-open cualquier fallo vuelve a abrir.
            self._notify(CircuitState.OPEN)
            self._opened_at = time.monotonic()
        elif self._failures >= self.failure_threshold:
            self._notify(CircuitState.OPEN)
            self._opened_at = time.monotonic()
