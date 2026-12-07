"""FEAT008 / US008: evaluación RAG con LLM-as-judge.

Los tests usan un transporte ``chat`` inyectado (``FakeChat``) para devolver
respuestas de modelo controladas, de modo que no requieren red ni BD.
"""

from __future__ import annotations

import pytest

from rag_agent_tool.evaluation.metrics import (
    answer_relevance,
    context_precision_at_k,
    evaluate_answer,
    evaluate_question,
    faithfulness,
    hallucination_count,
    recall_at_k,
)


class FakeChat:
    """Transporte LLM que devuelve respuestas JSON controladas por test.

    Si se pasa ``responses=[...]`` se consumen las respuestas en orden.
    Si no, responde con veredictos constantes (verdict 1 por defecto).
    """

    def __init__(self, *, verdicts: bool = True, responses: list[str] | None = None):
        if responses is not None:
            self._responses = list(responses)
        else:
            self._constant = True
            self._verdict = 1 if verdicts else 0
            self._responses = None

    def __call__(self, prompt: str) -> str:
        if self._responses is not None:
            if not self._responses:
                raise AssertionError("FakeChat: sin respuestas pre-scripteadas")
            return self._responses.pop(0)
        verdicts = ",".join(
            '{"id": %d, "verdict": %d}' % (i + 1, self._verdict) for i in range(3)
        )
        return '{"verdicts": [' + verdicts + "]}"


# ---------------------------------------------------------------------------
# Context Precision@k
# ---------------------------------------------------------------------------


def test_context_precision_all_relevant():
    result = context_precision_at_k(
        "q", "resp", ["A", "B", "C"], chat=FakeChat(verdicts=True)
    )
    assert result["score"] == 1.0
    assert result["verdicts"] == [1, 1, 1]


def test_context_precision_partial():
    # dos contextos relevantes, uno no: precision@3 = 2/3
    chat = FakeChat(
        responses=[
            '{"verdicts": [{"id": 1, "verdict": 1}, {"id": 2, "verdict": 1}, {"id": 3, "verdict": 0}]}',
        ]
    )
    result = context_precision_at_k("q", "resp", ["A", "B", "C"], chat=chat)
    assert result["score"] == pytest.approx(2 / 3)
    assert result["verdicts"] == [1, 1, 0]


def test_context_precision_empty():
    result = context_precision_at_k(
        "q", "resp", [], chat=FakeChat(verdicts=True)
    )
    assert result["score"] == 0.0
    assert result["verdicts"] == []


def test_context_precision_requires_chat():
    with pytest.raises(Exception):
        context_precision_at_k("q", "resp", ["A"])


def test_context_precision_handles_dict_contexts():
    result = context_precision_at_k(
        "q", "resp", [{"text": "A"}, {"text": "B"}], chat=FakeChat(verdicts=True)
    )
    assert result["score"] == 1.0


def test_context_texts_accepts_retrieve_shape_and_text_alias():
    from rag_agent_tool.evaluation.metrics import _context_texts

    assert _context_texts(
        [
            {"id": 1, "content": "A", "source": "s.pdf", "score": 0.9},
            {"id": 2, "content": "", "text": "fallback"},
            "C",
        ]
    ) == ["A", "fallback", "C"]


def test_context_precision_handles_numbered_ids():
    chat = FakeChat(
        responses=['{"verdicts": [{"id": 2, "verdict": 1}, {"id": 1, "verdict": 0}]}']
    )
    result = context_precision_at_k("q", "resp", ["A", "B", "C"], chat=chat)
    assert result["verdicts"] == [0, 1, 0]


# ---------------------------------------------------------------------------
# Recall@k
# ---------------------------------------------------------------------------


def test_recall_at_k():
    chat = FakeChat(
        responses=[
            '{"verdicts": [{"id": 1, "verdict": 1}, {"id": 2, "verdict": 1}, {"id": 3, "verdict": 0}]}',
        ]
    )
    result = recall_at_k("q", "resp", ["A", "B", "C"], chat=chat)
    assert result["score"] == pytest.approx(0.6667)
    assert result["relevant_count"] == 2


def test_recall_empty():
    result = recall_at_k("q", "resp", [], chat=FakeChat(verdicts=True))
    assert result["score"] == 0.0
    assert result["relevant_count"] == 0


def test_recall_all_relevant():
    result = recall_at_k("q", "resp", ["A", "B"], chat=FakeChat(verdicts=True))
    assert result["score"] == 1.0
    assert result["relevant_count"] == 2


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------


def test_faithfulness_all_supported():
    chat = FakeChat(
        responses=[
            '{"statements": ["s1", "s2"]}',
            '{"verdicts": [{"id": 1, "verdict": 1}, {"id": 2, "verdict": 1}]}',
        ]
    )
    result = faithfulness("q", "resp", ["A", "B"], chat=chat)
    assert result["score"] == 1.0
    assert len(result["statements"]) == 2
    assert result["verdicts"] == [1, 1]


def test_faithfulness_partial():
    chat = FakeChat(
        responses=[
            '{"statements": ["s1", "s2"]}',
            '{"verdicts": [{"id": 1, "verdict": 1}, {"id": 2, "verdict": 0}]}',
        ]
    )
    result = faithfulness("q", "resp", ["A", "B"], chat=chat)
    assert result["score"] == pytest.approx(0.5)


def test_faithfulness_empty_answer_scores_zero():
    result = faithfulness("q", "   ", ["A"], chat=FakeChat(verdicts=True))
    assert result["score"] == 0.0


def test_faithfulness_no_statements_scores_one():
    chat = FakeChat(responses=['{"statements": []}'])
    result = faithfulness("q", "resp", ["A"], chat=chat)
    assert result["score"] == 1.0


# ---------------------------------------------------------------------------
# Answer relevance y hallucination count
# ---------------------------------------------------------------------------


def test_answer_relevance_true():
    result = answer_relevance(
        "q", "resp", chat=FakeChat(responses=['{"relevant": true, "reason": "ok"}'])
    )
    assert result["relevant"] is True


def test_answer_relevance_false():
    result = answer_relevance(
        "q", "resp", chat=FakeChat(responses=['{"relevant": false, "reason": "no"}'])
    )
    assert result["relevant"] is False


def test_answer_relevance_requires_chat():
    with pytest.raises(Exception):
        answer_relevance("q", "resp")


def test_hallucination_count_none():
    result = hallucination_count(
        "q", "resp", ["A", "B"], chat=FakeChat(responses=['{"hallucinations": []}'])
    )
    assert result["count"] == 0
    assert result["hallucinations"] == []


def test_hallucination_count_found():
    result = hallucination_count(
        "q", "resp", ["A"],
        chat=FakeChat(responses=['{"hallucinations": ["no soportado"]}']),
    )
    assert result["count"] == 1
    assert result["hallucinations"] == ["no soportado"]


def test_hallucination_count_empty_context():
    result = hallucination_count("q", "resp", [], chat=FakeChat(responses=[]))
    assert result["count"] == 0


# ---------------------------------------------------------------------------
# evaluate_answer (todas las métricas juntas)
# ---------------------------------------------------------------------------


def test_evaluate_answer_runs_all_metrics():
    chat = FakeChat(
        responses=[
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}, {"id": 2, "verdict": 1, "reason": "ok"}]}',
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}]}',
            '{"statements": ["La respuesta es correcta"]}',
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}]}',
            '{"relevant": true, "reason": "ok"}',
            '{"hallucinations": []}',
        ]
    )
    result = evaluate_answer("q", "resp", ["A", "B"], chat=chat)
    assert set(result) == {
        "context_precision",
        "recall",
        "faithfulness",
        "answer_relevance",
        "hallucination_count",
    }
    assert result["context_precision"]["score"] == 1.0
    assert result["faithfulness"]["score"] == 1.0
    assert result["answer_relevance"]["relevant"] is True
    assert result["hallucination_count"]["count"] == 0


def test_evaluate_answer_requires_chat():
    with pytest.raises(Exception):
        evaluate_answer("q", "resp", ["A"])


# ---------------------------------------------------------------------------
# evaluate_question (pipeline completo)
# ---------------------------------------------------------------------------


def test_evaluate_question_pipeline_with_injections():
    """``evaluate_question`` corre retrieve + answer y evalúa el resultado."""
    chat = FakeChat(
        responses=[
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}, {"id": 2, "verdict": 1, "reason": "ok"}]}',
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}]}',
            '{"statements": ["La respuesta es correcta"]}',
            '{"verdicts": [{"id": 1, "verdict": 1, "reason": "ok"}]}',
            '{"relevant": true, "reason": "ok"}',
            '{"hallucinations": []}',
        ]
    )
    # Forma real que devuelve retrieve(): la clave es "content".
    chunks = [
        {"id": "1", "content": "contexto A", "source": "s.pdf", "score": 0.9},
        {"id": "2", "content": "contexto B", "source": "s.pdf", "score": 0.8},
    ]

    def fake_retrieve(question, *, top_k=None, source=None):
        return chunks

    def fake_answer(question, *, top_k=None, source=None, chunks=None):
        return {"answer": "La respuesta fundamentada.", "sources": ["s.pdf"]}

    result = evaluate_question(
        "Cual es la respuesta?", chat=chat, retrieve_fn=fake_retrieve, answer_fn=fake_answer
    )
    assert "answer" in result
    assert "metrics" in result
    assert result["answer"] == "La respuesta fundamentada."
    assert result["contexts"] == ["contexto A", "contexto B"]
    assert result["metrics"]["faithfulness"]["score"] >= 0.0
    assert result["metrics"]["hallucination_count"]["count"] == 0


def test_api_evaluate_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import app

    def fake_evaluate_question(question, *, top_k=None, source=None, **kwargs):
        return {
            "question": question,
            "answer": "ok",
            "sources": ["s.pdf"],
            "metrics": {"faithfulness": {"score": 1.0}},
        }

    monkeypatch.setattr(
        "rag_agent_tool.evaluation.metrics.evaluate_question", fake_evaluate_question
    )

    with TestClient(app) as client:
        response = client.post("/evaluate", json={"question": "q"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "q"
    assert body["answer"] == "ok"
    assert body["sources"] == ["s.pdf"]
    assert body["metrics"]["faithfulness"]["score"] == 1.0