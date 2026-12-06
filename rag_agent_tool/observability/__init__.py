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
    CACHE_HITS,
    CACHE_MISSES,
    CIRCUIT_BREAKER_STATE,
    DEGRADED_RESPONSES,
    ERRORS,
    ESTIMATED_COST_USD,
    OPERATION_LATENCY,
    OPERATIONS,
    TOKENS_TOTAL,
    record_cache_hit,
    record_cache_miss,
    record_circuit_breaker,
    record_degraded,
    record_estimated_cost,
    record_tokens,
    render_metrics,
    track_llm_call,
    track_op,
)

__all__ = [
    "ERRORS",
    "OPERATIONS",
    "OPERATION_LATENCY",
    "ContextFilter",
    "JsonFormatter",
    "TextFormatter",
    "CACHE_HITS",
    "CACHE_MISSES",
    "CIRCUIT_BREAKER_STATE",
    "DEGRADED_RESPONSES",
    "ESTIMATED_COST_USD",
    "TOKENS_TOTAL",
    "get_logger",
    "get_request_id",
    "new_request_id",
    "render_metrics",
    "record_cache_hit",
    "record_cache_miss",
    "record_circuit_breaker",
    "record_degraded",
    "record_estimated_cost",
    "record_tokens",
    "reset_request_id",
    "set_request_id",
    "setup_logging",
    "track_llm_call",
    "track_op",
]
