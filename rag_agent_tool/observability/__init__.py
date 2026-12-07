"""Observabilidad: logging estructurado, request-id y métricas Prometheus."""

from __future__ import annotations

from rag_agent_tool.observability.async_logging import (
    AsyncLogManager,
    ContextInjectorFilter,
    JsonFormatter as AsyncJsonFormatter,
    TextFormatter as AsyncTextFormatter,
    get_logger as async_get_logger,
    reset_ip,
    reset_operation,
    reset_component,
    reset_user,
    set_ip,
    set_operation,
    set_component,
    set_user,
    setup_async_logging,
    stop_async_logging,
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
    OPERATIONS,
    OPERATION_LATENCY,
    track_op,
)
from rag_agent_tool.observability.metrics import render_metrics

__all__ = [
    "ERRORS",
    "OPERATIONS",
    "OPERATION_LATENCY",
    "AsyncLogManager",
    "ContextFilter",
    "ContextInjectorFilter",
    "JsonFormatter",
    "TextFormatter",
    "AsyncJsonFormatter",
    "AsyncTextFormatter",
    "get_logger",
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