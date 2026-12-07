"""Métricas RAG con LLM-as-judge.

Implementa las dos métricas descritas en ``docs/evaluation.md`` siguiendo
el *RAG with Python Cookbook* (cap. 10):

- **Context Precision@k**: ¿son relevantes los fragmentos recuperados?
- **Faithfulness**: ¿cada afirmación de la respuesta se deduce del contexto?

El transporte LLM es inyectable (``chat``) para poder evaluar sin red.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, Optional

from rag_agent_tool.utils.llm import ChatFn, chat_json

CONTEXT_PRECISION_PROMPT = """You are evaluating a retrieval-augmented generation system.

Question: {question}
Answer: {answer}

Retrieved contexts:
{contexts}

For each context, decide whether it was useful to derive the answer.
Return ONLY a JSON object with this exact shape:
{{"verdicts": [{{"id": 1, "verdict": 0, "reason": "..."}}]}}

Use verdict 1 when the context is relevant/useful and 0 when it is not.
Include one entry per context id, in order."""

DECOMPOSE_PROMPT = """Break the answer below into atomic, self-contained statements.
Resolve pronouns and ambiguous references using the question. Do not add information.

Question: {question}
Answer: {answer}

Return ONLY a JSON object with this exact shape:
{{"statements": ["statement 1", "statement 2"]}}"""

FAITHFULNESS_PROMPT = """You are judging whether statements are supported by the context.

Context:
{context}

Statements:
{statements}

For each statement, decide if it can be directly inferred from the context.
Return ONLY a JSON object with this exact shape:
{{"verdicts": [{{"id": 1, "verdict": 0, "reason": "..."}}]}}

Use verdict 1 when the statement is supported and 0 when it is not."""


RECALL_PROMPT = """You are evaluating a retrieval-augmented generation system.

Question: {question}
Answer: {answer}

Retrieved contexts:
{contexts}

For each context, decide whether it is relevant to the question (regardless of whether the answer used it).
Return ONLY a JSON object with this exact shape:
{{"verdicts": [{{"id": 1, "verdict": 0, "reason": "..."}}]}}

Use verdict 1 when the context is relevant to the question and 0 when it is not.
Include one entry per context id, in order."""

ANSWER_RELEVANCE_PROMPT = """You are evaluating whether an answer fully addresses a question.

Question: {question}
Answer: {answer}

Decide whether the answer fully and completely addresses the question.
Return ONLY a JSON object with this exact shape:
{{"relevant": true, "reason": "..."}}

Use true when the answer fully addresses the question and false when it is incomplete or off-topic."""

HALLUCINATION_PROMPT = """You are detecting hallucinations in a RAG system.

Question: {question}
Answer: {answer}
Context:
{context}

Identify statements in the answer that are NOT supported by the context (hallucinations).
Return ONLY a JSON object with this exact shape:
{{"hallucinations": ["statement 1", "statement 2"]}}

List each unsupported statement. If there are none, return an empty list."""


def _context_texts(contexts: Sequence[str | dict[str, Any]]) -> list[str]:
    """Normaliza chunks (dict) o textos a una lista de strings.

    Soporta diccionarios con clave ``content`` (el formato que devuelve
    ``retrieve()``) y ``text`` como alias para compatibilidad con evaluaciones
    previas.
    """
    texts: list[str] = []
    for ctx in contexts:
        if isinstance(ctx, dict):
            texts.append(str(ctx.get("content") or ctx.get("text") or ""))
        else:
            texts.append(str(ctx))
    return texts


def _verdicts_by_id(payload: dict[str, Any], size: int) -> list[int]:
    verdicts = [0] * size
    for item in payload.get("verdicts", []):
        try:
            idx = int(item.get("id", 0)) - 1
            value = 1 if int(item.get("verdict", 0)) else 0
        except (TypeError, ValueError):
            continue
        if 0 <= idx < size:
            verdicts[idx] = value
    return verdicts


def context_precision_at_k(
    question: str,
    answer: str,
    contexts: Sequence[str | dict[str, Any]],
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Calcula Context Precision@k con veredictos binarios por fragmento.

    Fórmula (RAG with Python Cookbook):

    ``score = Σ(precision@i · verdict_i) / Σ(verdict_i)``.
    """

    texts = _context_texts(contexts)
    if not texts:
        return {"score": 0.0, "verdicts": []}

    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(texts, 1))
    prompt = CONTEXT_PRECISION_PROMPT.format(
        question=question, answer=answer, contexts=numbered
    )
    payload = chat_json(prompt, chat=chat, component="judge")
    verdicts = _verdicts_by_id(payload, len(texts))

    # Context Precision@k = sum(precision@i * verdict_i) / k, donde k es el
    # número total de contextos. Para [1,1,0] con k=3: (1 + 1 + 0)/3 = 2/3.
    denominator = len(texts)
    numerator = sum(
        (sum(verdicts[: i + 1]) / (i + 1)) * verdicts[i] for i in range(len(verdicts))
    )
    return {
        "score": numerator / denominator,
        "verdicts": verdicts,
    }


def faithfulness(
    question: str,
    answer: str,
    contexts: Sequence[str | dict[str, Any]],
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Calcula Faithfulness: proporción de afirmaciones soportadas por el contexto."""

    texts = _context_texts(contexts)
    if not answer.strip() or not texts:
        return {"score": 0.0, "statements": [], "verdicts": []}

    decomposition = chat_json(
        DECOMPOSE_PROMPT.format(question=question, answer=answer),
        chat=chat,
        component="judge",
    )
    statements = [str(s).strip() for s in decomposition.get("statements", []) if str(s).strip()]
    if not statements:
        return {"score": 1.0, "statements": [], "verdicts": []}

    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(statements, 1))
    prompt = FAITHFULNESS_PROMPT.format(
        context="\n\n".join(texts), statements=numbered
    )
    payload = chat_json(prompt, chat=chat, component="judge")
    verdicts = _verdicts_by_id(payload, len(statements))

    return {
        "score": round(sum(verdicts) / len(statements), 4),
        "statements": statements,
        "verdicts": verdicts,
    }


def recall_at_k(
    question: str,
    answer: str,
    contexts: Sequence[str | dict[str, Any]],
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Calcula Recall@k: proporción de contextos relevantos recuperados.

    Complementa a Context Precision@k: mientras Precision mide si los
    contextos recuperados son relevantes, Recall mide si los contextos
    relevantos están presentes entre los recuperados.
    """

    texts = _context_texts(contexts)
    if not texts:
        return {"score": 0.0, "verdicts": [], "relevant_count": 0}

    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(texts, 1))
    prompt = RECALL_PROMPT.format(question=question, answer=answer, contexts=numbered)
    payload = chat_json(prompt, chat=chat, component="judge")
    verdicts = _verdicts_by_id(payload, len(texts))

    relevant_count = sum(verdicts)
    return {
        "score": round(relevant_count / len(texts), 4),
        "relevant_count": relevant_count,
        "total": len(texts),
        "verdicts": verdicts,
    }


def answer_relevance(
    question: str,
    answer: str,
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Calcula si la respuesta responde completamente a la pregunta."""

    prompt = ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)
    payload = chat_json(prompt, chat=chat, component="judge")
    return {
        "relevant": bool(payload.get("relevant", False)),
        "reason": str(payload.get("reason", "")),
    }


def hallucination_count(
    question: str,
    answer: str,
    contexts: Sequence[str | dict[str, Any]],
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Detecta afirmaciones en la respuesta no soportadas por el contexto."""

    texts = _context_texts(contexts)
    context = "\n\n".join(texts)
    if not context:
        return {"hallucinations": [], "count": 0}

    prompt = HALLUCINATION_PROMPT.format(question=question, answer=answer, context=context)
    payload = chat_json(prompt, chat=chat, component="judge")
    hallucinations = [str(h).strip() for h in payload.get("hallucinations", []) if str(h).strip()]
    return {
        "hallucinations": hallucinations,
        "count": len(hallucinations),
    }


def evaluate_answer(
    question: str,
    answer: str,
    contexts: Sequence[str | dict[str, Any]],
    *,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    """Devuelve todas las métricas para una pregunta, respuesta y contexto."""

    return {
        "context_precision": context_precision_at_k(
            question, answer, contexts, chat=chat
        ),
        "recall": recall_at_k(question, answer, contexts, chat=chat),
        "faithfulness": faithfulness(question, answer, contexts, chat=chat),
        "answer_relevance": answer_relevance(question, answer, chat=chat),
        "hallucination_count": hallucination_count(
            question, answer, contexts, chat=chat
        ),
    }


def evaluate_question(
    question: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    chat: ChatFn | None = None,
    retrieve_fn: Optional[Callable[..., list[dict[str, Any]]]] = None,
    answer_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline RAG completo y evalúa el resultado.

    Útil para *smoke tests* y para construir un dataset de evaluación.
    """

    from rag_agent_tool.generation.generation import Generator as _default_generator
    from rag_agent_tool.retrieval.retrieve import retrieve as _default_retrieve

    retrieve = retrieve_fn or _default_retrieve
    answer = answer_fn or _default_generator().answer

    chunks = retrieve(question, top_k=top_k, source=source)
    result = answer(question, top_k=top_k, source=source, chunks=chunks)
    metrics = evaluate_answer(question, result.get("answer", ""), chunks, chat=chat)
    return {
        "question": question,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "contexts": _context_texts(chunks),
        "metrics": metrics,
    }