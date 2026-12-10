"""Circuit breaker: estados, fallos, recuperación y envoltura de errores."""

from __future__ import annotations

import time

import pytest

from rag_agent_tool.utils.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
)


def _mono(monkeypatch, value: float) -> list[float]:
    """Fija ``time.monotonic`` a ``value`` y devuelve la lista mutable usada."""
    holder = {"now": value}
    monkeypatch.setattr(time, "monotonic", lambda: holder["now"])
    return holder


# ---------------------------------------------------------------------------
# Estados y transiciones
# ---------------------------------------------------------------------------


def test_breaker_starts_closed_and_passes_calls():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=30.0)
    assert cb.state == CircuitState.CLOSED
    assert cb.call(lambda: "ok") == "ok"
    assert cb.state == CircuitState.CLOSED
    assert cb.failures == 0


def test_breaker_opens_after_threshold_failures(monkeypatch):
    _ = _mono(monkeypatch, 100.0)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=30.0)

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.CLOSED
    assert cb.failures == 1

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN
    assert cb.failures == 2


def test_breaker_rejects_while_open(monkeypatch):
    _ = _mono(monkeypatch, 100.0)
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=30.0)

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN

    # Abierto: rechaza sin siquiera llamar a fn.
    calls = {"n": 0}

    def guarded():
        calls["n"] += 1
        return "ok"

    with pytest.raises(CircuitBreakerError, match="Circuit breaker abierto"):
        cb.call(guarded)
    assert calls["n"] == 0
    assert cb.state == CircuitState.OPEN


# ---------------------------------------------------------------------------
# Recuperación (half-open)
# ---------------------------------------------------------------------------


def test_breaker_half_open_after_recovery_timeout(monkeypatch):
    holder = _mono(monkeypatch, 100.0)
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=30.0)

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN

    # Pasamos el recovery_timeout: pasa a half-open y deja entrar una llamada.
    holder["now"] = 131.0  # 100 + 30 + 1
    assert cb._is_allowed() is True
    assert cb.state == CircuitState.HALF_OPEN


def test_breaker_half_open_success_closes(monkeypatch):
    holder = _mono(monkeypatch, 100.0)
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=30.0)

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN

    holder["now"] = 131.0
    assert cb.call(lambda: "recovered") == "recovered"
    assert cb.state == CircuitState.CLOSED
    assert cb.failures == 0


def test_breaker_half_open_failure_reopens(monkeypatch):
    holder = _mono(monkeypatch, 100.0)
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=30.0)

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN

    holder["now"] = 131.0
    with pytest.raises(ValueError):
        cb.call(boom)
    assert cb.state == CircuitState.OPEN
    assert cb.failures == 2  # 1 del primer fallo + 1 del fallo en half-open


# ---------------------------------------------------------------------------
# Notificación de transiciones
# ---------------------------------------------------------------------------


def test_breaker_notifies_transitions(monkeypatch):
    holder = _mono(monkeypatch, 100.0)
    transitions: list[str] = []

    cb = CircuitBreaker(
        failure_threshold=1,
        recovery_timeout=30.0,
        on_transition=lambda s: transitions.append(s.value),
    )

    def boom():
        raise ValueError("transient")

    with pytest.raises(ValueError):
        cb.call(boom)
    assert transitions == ["open"]

    holder["now"] = 131.0
    # Al pasar el recovery_timeout entra a half_open (notificado en _is_allowed)
    # y el éxito cierra de nuevo (notificado en _on_success).
    assert cb.call(lambda: "ok") == "ok"
    assert transitions == ["open", "half_open", "closed"]
