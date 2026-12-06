"""FEAT009: observabilidad (logs JSON, request-id, métricas Prometheus)."""

from __future__ import annotations

import io
import json
import logging

import pytest
from fastapi.testclient import TestClient

from rag_agent_tool.observability.context import (
    reset_request_id,
    set_request_id,
)
from rag_agent_tool.observability.logging import ContextFilter, JsonFormatter
from rag_agent_tool.observability.metrics import (
    Counter,
    Histogram,
    render_metrics,
    track_tool,
)

# ---------------------------------------------------------------------------
# Métricas (Counter/Histogram/render_metrics/track_tool)
# ---------------------------------------------------------------------------


def test_counter_inc_and_render_format():
    counter = Counter("test_total", "Contador de prueba.", ("kind",))
    counter.labels(kind="a").inc(2)
    counter.labels(kind="a").inc()
    counter.labels(kind="b").inc()

    out = render_metrics()
    assert "# HELP test_total Contador de prueba." in out
    assert "# TYPE test_total counter" in out
    assert 'test_total{kind="a"} 3' in out
    assert 'test_total{kind="b"} 1' in out


def test_counter_requires_labels_before_inc():
    counter = Counter("test_labeled_total", "Sin etiquetas directas.", ("kind",))
    with pytest.raises(ValueError):
        counter.inc()
    with pytest.raises(ValueError):
        counter.labels(other="x").inc()


def test_histogram_buckets_are_cumulative():
    hist = Histogram(
        "test_latency_seconds", "Histograma de prueba.", buckets=(0.1, 1.0)
    )
    hist.observe(0.05)
    hist.observe(0.5)
    hist.observe(2.0)  # solo entra en +Inf

    out = render_metrics()
    assert 'test_latency_seconds_bucket{le="0.1"} 1' in out
    assert 'test_latency_seconds_bucket{le="1"} 2' in out
    assert 'test_latency_seconds_bucket{le="+Inf"} 3' in out
    assert "test_latency_seconds_count 3" in out
    sum_line = next(
        line for line in out.splitlines() if line.startswith("test_latency_seconds_sum")
    )
    assert float(sum_line.split()[-1]) == pytest.approx(2.55)


def test_label_values_are_escaped():
    counter = Counter("test_escape_total", "Escapado.", ("v",))
    counter.labels(v='say "hi"\n').inc()
    out = render_metrics()
    assert 'test_escape_total{v="say \\"hi\\"\\n"} 1' in out


def test_track_tool_counts_ok_and_error():
    @track_tool("test_tool_ok")
    def ok(x: int) -> int:
        return x * 2

    assert ok(2) == 4

    @track_tool("test_tool_fail")
    def bad() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError):
        bad()

    out = render_metrics()
    assert 'rag_tool_calls_total{status="ok",tool="test_tool_ok"} 1' in out
    assert 'rag_tool_calls_total{status="error",tool="test_tool_fail"} 1' in out
    assert 'rag_tool_duration_seconds_count{tool="test_tool_ok"} 1' in out


# ---------------------------------------------------------------------------
# Logging estructurado: JSON, request-id y extras
# ---------------------------------------------------------------------------


def _capture_logger(name: str = "test.rag") -> tuple[logging.Logger, io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(ContextFilter())
    logger = logging.getLogger(name)
    logger.handlers[:] = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger, stream


def test_json_formatter_emits_one_valid_json_line():
    logger, stream = _capture_logger()
    logger.info("hola")
    payload = json.loads(stream.getvalue())
    assert payload["msg"] == "hola"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "test.rag"
    assert payload["ts"].startswith("20")  # ISO UTC


def test_request_id_is_injected_from_context():
    logger, stream = _capture_logger()
    token = set_request_id("rid-abc-123")
    try:
        logger.info("con-correlacion")
    finally:
        reset_request_id(token)

    payload = json.loads(stream.getvalue())
    assert payload["request_id"] == "rid-abc-123"


def test_extras_are_serialized():
    logger, stream = _capture_logger()
    logger.info(
        "evento",
        extra={"event": "llm_call", "component": "generation", "duration_ms": 12.5},
    )
    payload = json.loads(stream.getvalue())
    assert payload["event"] == "llm_call"
    assert payload["component"] == "generation"
    assert payload["duration_ms"] == 12.5


def test_request_id_defaults_to_dash():
    logger, stream = _capture_logger()
    logger.info("sin-rid")
    payload = json.loads(stream.getvalue())
    assert payload["request_id"] == "-"


# ---------------------------------------------------------------------------
# API de observabilidad: /metrics y correlación por request-id
# ---------------------------------------------------------------------------

from api.app import app  # noqa: E402

client = TestClient(app)


def test_metrics_endpoint_exposes_prometheus_format():
    client.get("/sources")  # genera tráfico previo visible en /metrics
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "# TYPE rag_http_requests_total counter" in response.text
    assert 'path="/sources"' in response.text


def test_incoming_request_id_is_echoed():
    response = client.get("/sources", headers={"X-Request-ID": "correlador-1"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "correlador-1"


def test_request_id_is_generated_when_missing():
    response = client.get("/sources")
    rid = response.headers["X-Request-ID"]
    assert len(rid) == 32
    assert set(rid) <= set("0123456789abcdef")


def test_unmatched_paths_do_not_explode_cardinality():
    client.get("/ruta-inexistente-xyz")
    response = client.get("/metrics")
    assert 'path="<unmatched>"' in response.text
    # la ruta cruda solo aparece en logs, no en las etiquetas de la métrica
    series_lines = [
        line
        for line in response.text.splitlines()
        if line.startswith("rag_http_requests_total{")
    ]
    assert all("ruta-inexistente" not in line for line in series_lines)
