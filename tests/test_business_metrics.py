"""Métricas de negocio: record_* y render_metrics."""

from __future__ import annotations

from rag_agent_tool.observability.metrics import (
    record_cache_hit,
    record_cache_miss,
    record_circuit_breaker,
    record_degraded,
    record_estimated_cost,
    record_tokens,
    render_metrics,
)


def test_record_tokens_and_render():
    record_tokens("generation", 120)
    record_tokens("generation", 30)
    record_tokens("judge", 50)

    out = render_metrics()
    assert 'rag_llm_tokens_total{component="generation"} 150' in out
    assert 'rag_llm_tokens_total{component="judge"} 50' in out
    assert "# TYPE rag_llm_tokens_total counter" in out


def test_record_estimated_cost_and_render():
    record_estimated_cost("generation", 0.0015)
    record_estimated_cost("generation", 0.0006)
    record_estimated_cost("judge", 0.003)

    out = render_metrics()
    assert 'rag_llm_estimated_cost_usd_total{component="generation"} 0.0021' in out
    assert 'rag_llm_estimated_cost_usd_total{component="judge"} 0.003' in out


def test_record_degraded_and_render():
    record_degraded("retrieval")
    record_degraded("retrieval")
    record_degraded("generation")

    out = render_metrics()
    assert 'rag_degraded_responses_total{component="retrieval"} 2' in out
    assert 'rag_degraded_responses_total{component="generation"} 1' in out


def test_record_cache_hit_and_miss_and_render():
    record_cache_hit("retrieve")
    record_cache_hit("retrieve")
    record_cache_miss("retrieve")
    record_cache_miss("semantic")

    out = render_metrics()
    assert 'rag_cache_hits_total{cache="retrieve"} 2' in out
    assert 'rag_cache_misses_total{cache="retrieve"} 1' in out
    assert 'rag_cache_misses_total{cache="semantic"} 1' in out


def test_record_circuit_breaker_and_render():
    record_circuit_breaker("closed")
    record_circuit_breaker("open")
    record_circuit_breaker("half_open")
    record_circuit_breaker("open")

    out = render_metrics()
    assert 'rag_circuit_breaker_state_total{state="closed"} 1' in out
    assert 'rag_circuit_breaker_state_total{state="open"} 2' in out
    assert 'rag_circuit_breaker_state_total{state="half_open"} 1' in out


def test_metrics_are_isolated_between_tests():
    """El autouse fixture de conftest limpia los valores: este test parte de cero."""
    out = render_metrics()
    # Las métricas están registradas (siempre imprimen #HELP/#TYPE) pero sin valores.
    assert not any(
        line.startswith("rag_llm_tokens_total{") for line in out.splitlines()
    )

    record_tokens("generation", 1)
    out = render_metrics()
    assert 'rag_llm_tokens_total{component="generation"} 1' in out
