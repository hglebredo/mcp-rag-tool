"""Classificación de errores por tipo (recomendación 3): degradar según la
causa, no por coincidencia de texto."""

from __future__ import annotations

import pytest

from rag_agent_tool.agent.agentic import (
    TransientKind,
    classify_transient,
)


def test_value_errors_are_invalid():
    assert classify_transient(ValueError("bad argument")) is TransientKind.INVALID
    assert classify_transient(TypeError("wrong type")) is TransientKind.INVALID
    assert classify_transient(KeyError("missing key")) is TransientKind.INVALID


def test_timeout_is_timeout_kind():
    assert classify_transient(TimeoutError("timed out")) is TransientKind.TIMEOUT


def test_transient_markers_map_to_rate_limit_and_server():
    assert classify_transient(RuntimeError("429 rate limit exceeded")) is TransientKind.RATE_LIMIT
    assert classify_transient(RuntimeError("rate limit exceeded")) is TransientKind.RATE_LIMIT
    assert classify_transient(RuntimeError("503 service unavailable")) is TransientKind.SERVER
    assert classify_transient(RuntimeError("502 bad gateway")) is TransientKind.SERVER
    assert classify_transient(RuntimeError("500 internal server error")) is TransientKind.SERVER


def test_non_transient_runtime_is_no_evidence():
    # Un RuntimeError sin marcador transitorio: no se puede inferir la causa.
    assert classify_transient(RuntimeError("unexpected failure")) is TransientKind.NO_EVIDENCE


def test_none_returns_no_evidence():
    assert classify_transient(None) is TransientKind.NO_EVIDENCE
