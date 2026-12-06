"""Tests específicos de métricas con mock del LLM.

Verifica ``context_precision``, ``faithfulness``, ``recall`` y
``hallucination_count`` con un mock del transporte LLM (``chat``), comprobando
también qué se envía al juez (prompt con los contextos/declensiones).
"""

from __future__ import annotations

import pytest

from rag_agent_tool.evaluation.metrics import (
    context_precision_at_k,
    faithfulness,
    hallucination_count,
    recall_at_k,
)


def _verdicts_response(*verdicts: int) -> str:
    """JSON de veredictos: ``[{"id": 1, "verdict": 1}, ...]``."""
    items = ", ".join(
        f'{{"id": {i + 1}, "verdict": {v}}}' for i, v in enumerate(verdicts)
    )
    return f'{{"verdicts": [{items}]}}'


class MockJudge:
    """Mock del transporte LLM: devuelve respuestas en orden y registra prompts."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self.responses:
            raise AssertionError("MockJudge: respuesta no esperada")
        return self.responses.pop(0)


# ---------------------------------------------------------------------------
# context_precision
# ---------------------------------------------------------------------------


def test_context_precision_with_llm_mock():
    mock = MockJudge([_verdicts_response(1, 0, 1)])
    result = context_precision_at_k(
        "Qué es el transporte?",
        "El transporte es stdio [1].",
        ["A", "B", "C"],
        chat=mock,
    )
    assert len(mock.calls) == 1
    assert "A" in mock.calls[0] and "B" in mock.calls[0] and "C" in mock.calls[0]
    assert result["verdicts"] == [1, 0, 1]
    # precision@3 = Σ (cumulative precision@i)·verdict_i / k = (1 + 0 + 2/3) / 3
    assert result["score"] == pytest.approx((1 + 0 + 2 / 3) / 3)


def test_context_precision_score_is_one_when_all_relevant():
    mock = MockJudge([_verdicts_response(1, 1)])
    result = context_precision_at_k("q", "r", ["A", "B"], chat=mock)
    assert result["score"] == 1.0
    assert result["verdicts"] == [1, 1]


# ---------------------------------------------------------------------------
# faithfulness
# ---------------------------------------------------------------------------


def test_faithfulness_with_llm_mock():
    mock = MockJudge(
        ['{"statements": ["s1", "s2", "s3"]}', _verdicts_response(1, 1, 0)]
    )
    result = faithfulness("Pregunta?", "Respuesta.", ["ctx A", "ctx B"], chat=mock)
    assert len(mock.calls) == 2
    # La segunda llamada juzga cada declaración contra el contexto.
    assert "s1" in mock.calls[1] and "s3" in mock.calls[1]
    assert result["statements"] == ["s1", "s2", "s3"]
    assert result["verdicts"] == [1, 1, 0]
    # La puntuación se redondea a 4 decimales.
    assert result["score"] == pytest.approx(0.6667, abs=1e-9)


# ---------------------------------------------------------------------------
# recall
# ---------------------------------------------------------------------------


def test_recall_with_llm_mock():
    mock = MockJudge([_verdicts_response(1, 1, 0)])
    result = recall_at_k("q", "r", ["A", "B", "C"], chat=mock)
    assert result["verdicts"] == [1, 1, 0]
    assert result["relevant_count"] == 2
    assert result["total"] == 3
    assert result["score"] == pytest.approx(0.6667, abs=1e-9)


# ---------------------------------------------------------------------------
# hallucination_count
# ---------------------------------------------------------------------------


def test_hallucination_count_with_llm_mock():
    mock = MockJudge(['{"hallucinations": ["afirmación inventada"]}'])
    result = hallucination_count("q", "La BD es X y Y", ["ctx A"], chat=mock)
    assert len(mock.calls) == 1
    assert "La BD es X y Y" in mock.calls[0]
    assert result["hallucinations"] == ["afirmación inventada"]
    assert result["count"] == 1


def test_hallucination_count_zero_with_llm_mock():
    mock = MockJudge(['{"hallucinations": []}'])
    result = hallucination_count("q", "Respuesta.", ["ctx A"], chat=mock)
    assert result["count"] == 0
    assert result["hallucinations"] == []
