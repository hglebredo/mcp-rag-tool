"""Decorador @track_llm_call: instrumentación y degradación."""

from __future__ import annotations

import pytest

from rag_agent_tool.observability.metrics import render_metrics, track_llm_call


def _has_value_line(out: str, metric: str, **labels) -> bool:
    """Devuelve True si hay una línea de valor (no #HELP/#TYPE) para la métrica."""
    label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
    prefix = f'{metric}{{{label_str}}}'
    return any(line.startswith(prefix) for line in out.splitlines())


def test_track_llm_call_preserves_result():
    @track_llm_call("generation")
    def answer(prompt: str) -> str:
        return f"respuesta a: {prompt}"

    assert answer("hola") == "respuesta a: hola"

    out = render_metrics()
    assert not _has_value_line(out, "rag_degraded_responses_total", component="generation")


def test_track_llm_call_records_degraded_on_error():
    @track_llm_call("retrieval")
    def boom() -> str:
        raise ValueError("proveedor caído")

    with pytest.raises(ValueError, match="proveedor caído"):
        boom()

    out = render_metrics()
    assert _has_value_line(out, "rag_degraded_responses_total", component="retrieval")


def test_track_llm_call_default_component_is_llm():
    @track_llm_call()
    def ok() -> int:
        return 41

    assert ok() == 41

    out = render_metrics()
    assert not _has_value_line(out, "rag_degraded_responses_total", component="llm")
