"""Decorador de trazabilidad de tools + métricas Prometheus opcionales."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from functools import wraps
from time import perf_counter
from typing import Any, Callable, Iterator, TypeVar
from uuid import uuid4

from rag_agent_tool.observability.logging import get_logger, request_id_var

try:
    from prometheus_client import Counter, Histogram  # type: ignore

    TOOL_CALLS = Counter("rag_tool_calls_total", "Tool calls", ["tool", "status"])
    TOOL_LATENCY = Histogram("rag_tool_latency_seconds", "Tool latency", ["tool"])
    _PROM = True
except Exception:  # noqa: BLE001 - prometheus_client es opcional
    TOOL_CALLS = None
    TOOL_LATENCY = None
    _PROM = False

F = TypeVar("F", bound=Callable[..., Any])
logger = get_logger(__name__)


@contextmanager
def _measure(tool: str) -> Iterator[None]:
    start = perf_counter()
    status = "ok"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        elapsed = perf_counter() - start
        if _PROM and TOOL_CALLS and TOOL_LATENCY:
            TOOL_CALLS.labels(tool=tool, status=status).inc()
            TOOL_LATENCY.labels(tool=tool).observe(elapsed)
        logger.info(
            "tool.completed",
            extra={"tool": tool, "status": status, "elapsed_ms": round(elapsed * 1000, 2)},
        )


def track_tool(name: str) -> Callable[[F], F]:
    """Instrumenta una tool sin alterar su firma ni su docstring (contrato MCP)."""

    def decorator(func: F) -> F:
        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            request_id_var.set(request_id_var.get() or uuid4().hex)
            with _measure(name):
                return func(*args, **kwargs)

        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            request_id_var.set(request_id_var.get() or uuid4().hex)
            with _measure(name):
                return await func(*args, **kwargs)

        return (async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper)  # type: ignore[return-value]

    return decorator
