"""Observabilidad: logging estructurado, request-id y métricas Prometheus."""

from __future__ import annotations

from rag_agent_tool.observability.async_logging import (
    AsyncLogManager,
    ContextInjectorFilter,
    reset_component,
    reset_ip,
    reset_operation,
    reset_user,
    set_component,
    set_ip,
    set_operation,
    set_user,
    setup_async_logging,
    stop_async_logging,
)
from rag_agent_tool.observability.async_logging import (
    get_logger as async_get_logger,
)
from rag_agent_tool.observability.context import (
    get_request_id,
    new_request_id,
    reset_request_id,
    set_request_id,
)
from rag_agent_tool.observability.logging import (
    ContextFilter,
    JsonFormatter,
    TextFormatter,
    get_logger,
    setup_logging,
)
from rag_agent_tool.observability.metrics import (
    ERRORS,
    OPERATION_LATENCY,
    OPERATIONS,
    render_metrics,
)

__all__ = [
    "ERRORS",
    "OPERATIONS",
    "OPERATION_LATENCY",
    "AsyncLogManager",
    "ContextFilter",
    "ContextInjectorFilter",
    "JsonFormatter",
    "TextFormatter",
    "get_logger",
    "async_get_logger",
    "get_request_id",
    "new_request_id",
    "render_metrics",
    "reset_ip",
    "reset_operation",
    "reset_component",
    "reset_request_id",
    "reset_user",
    "set_ip",
    "set_operation",
    "set_component",
    "set_request_id",
    "set_user",
    "setup_logging",
    "setup_async_logging",
    "stop_async_logging",
    "track_op",
]
