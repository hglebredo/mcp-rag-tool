"""Modo agéntico opcional (retrieve → grade → rewrite)."""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag_agent_tool.generation.generator import answer
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.utils.llm import chat_completion

logger = get_logger(__name__)


def _rewrite_query(question: str, previous_answer: str) -> str:
    prompt = [
        {
            "role": "system",
            "content": (
                "Reescribe la consulta para recuperar mejor información. "
                "Devuelve solo la consulta reescrita, sin explicación."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Pregunta original: {question}\n"
                f"Respuesta insuficiente: {previous_answer}\n"
                "Consulta reescrita:"
            ),
        },
    ]
    rewritten = chat_completion(prompt).strip()
    return rewritten or question


def converse(
    question: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    history: list[dict[str, str]] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    history = history or []
    if not settings.agentic_enabled:
        result = answer(question, top_k=top_k, source=source)
        result.update(
            {
                "session_id": session_id,
                "history": [*history, {"role": "user", "content": question}],
                "agentic": {"enabled": False, "steps": 1},
            }
        )
        return result

    max_steps = max(1, settings.agentic_max_steps)
    current_question = question
    last_result: dict[str, Any] | None = None
    for step in range(1, max_steps + 1):
        last_result = answer(current_question, top_k=top_k, source=source)
        answer_text = last_result.get("answer", "")
        insufficient = "No encontré información suficiente" in answer_text
        if not insufficient or step == max_steps:
            last_result.update(
                {
                    "session_id": session_id,
                    "history": [
                        *history,
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer_text},
                    ],
                    "agentic": {
                        "enabled": True,
                        "steps": step,
                        "final_query": current_question,
                    },
                }
            )
            return last_result
        current_question = _rewrite_query(question, answer_text)
        logger.info("agentic.rewrite", extra={"step": step, "query": current_question})

    assert last_result is not None
    return last_result
