"""Observabilidad: logging estructurado, request-id y métricas Prometheus."""

from __future__ import annotations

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
    "ContextFilter",
    "JsonFormatter",
    "TextFormatter",
    "get_logger",
    "get_request_id",
    "new_request_id",
    "render_metrics",
    "reset_request_id",
    "set_request_id",
    "setup_logging",
    "track_op",
]