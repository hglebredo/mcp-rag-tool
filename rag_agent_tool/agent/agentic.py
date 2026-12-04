"""Modo agéntico opcional (retrieve → grade → rewrite).

Implementa el bucle ``retrieve → grade → (rewrite → retrieve)* → answer`` con
límite de pasos y degradación elegante. Tanto ``chat_completion`` como las
funciones de retrieve/grade/rewrite/answer son inyectables para probar el
bucle sin red ni base de datos.

Funciones públicas:
- ``rag_answer_agentic``: entrada principal del modo agéntico.
- ``resume_agentic``: reanuda (o reporta) una sesión agéntica.
- ``converse``: compatibilidad con el contrato existente de ``rag_converse``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from config.settings import get_settings
from rag_agent_tool.generation.generator import answer as _default_answer
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.retrieve import retrieve as _default_retrieve
from rag_agent_tool.utils.llm import chat_completion as _default_chat

logger = get_logger(__name__)

# Señal de que el juez considera la respuesta insuficiente.
_INSUFFICIENT_MARKER = "No encontré información suficiente"


# ── Juez y reescritura ─────────────────────────────────────────────────

def _grade(
    answer_text: str,
    *,
    grade_fn: Optional[Callable[[str], bool]] = None,
) -> bool:
    """Devuelve True si la respuesta es insuficiente (debe seguir el bucle)."""
    if grade_fn is not None:
        return grade_fn(answer_text)
    return _INSUFFICIENT_MARKER in answer_text


def _rewrite_query(
    question: str,
    previous_answer: str,
    *,
    rewrite_fn: Optional[Callable[[str, str], str]] = None,
    chat_fn: Callable[[list[dict[str, str]]], str] = _default_chat,
) -> str:
    if rewrite_fn is not None:
        return rewrite_fn(question, previous_answer) or question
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
    rewritten = chat_fn(prompt).strip()
    return rewritten or question


# ── API pública ────────────────────────────────────────────────────────

def rag_answer_agentic(
    question: str,
    *,
    top_k: Optional[int] = None,
    source: Optional[str] = None,
    max_steps: Optional[int] = None,
    retrieve_fn: Optional[Callable[..., list[dict[str, Any]]]] = None,
    answer_fn: Optional[Callable[..., dict[str, Any]]] = None,
    grade_fn: Optional[Callable[[str], bool]] = None,
    rewrite_fn: Optional[Callable[[str, str], str]] = None,
    chat_fn: Callable[[list[dict[str, str]]], str] = _default_chat,
    session_id: Optional[str] = None,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Bucle agéntico retrieve → grade → (rewrite → retrieve)* → answer.

    Args:
        question: Pregunta del usuario.
        top_k: Número máximo de fragmentos por paso.
        source: Filtra por fuente.
        max_steps: Límite de rondas (usa RAG_AGENTIC_MAX_STEPS si se omite).
        retrieve_fn / answer_fn / grade_fn / rewrite_fn: inyección para tests.
        chat_fn: cliente de chat para reescritura (solo si no se inyecta rewrite_fn).
        session_id / history: trazabilidad conversacional.

    Returns:
        dict con `answer`, `sources`, `context_chunks`, `model`, `temperature`,
        `agentic` (enabled, steps, final_query) e `history`.
    """
    settings = get_settings()
    history = history or []
    steps_limit = max(1, max_steps if max_steps is not None else settings.agentic_max_steps)

    retrieve = retrieve_fn or _default_retrieve
    answer = answer_fn or _default_answer

    current_question = question
    last_result: Optional[dict[str, Any]] = None

    for step in range(1, steps_limit + 1):
        chunks = retrieve(current_question, top_k=top_k, source=source)
        last_result = answer(
            current_question, top_k=top_k, source=source, chunks=chunks
        )
        answer_text = last_result.get("answer", "")
        insufficient = _grade(answer_text, grade_fn=grade_fn)

        if not insufficient or step == steps_limit:
            final = {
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
                    "degraded": insufficient and step == steps_limit,
                },
            }
            last_result.update(final)
            return last_result

        current_question = _rewrite_query(
            question, answer_text, rewrite_fn=rewrite_fn, chat_fn=chat_fn
        )
        logger.info(
            "agentic.rewrite",
            extra={"step": step, "query": current_question},
        )

    # Salvaguardia: nunca se sale del bucle sin devolver.
    assert last_result is not None
    return last_result


def resume_agentic(
    session_id: str,
    *,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Reanuda una sesión agéntica.

    Devuelve el estado conocido de la sesión. Si no hay sesión persistente,
    indica que no se pudo reanudar (degradación elegante).
    """
    return {
        "session_id": session_id,
        "resumed": False,
        "history": history or [],
        "agentic": {"enabled": True, "steps": 0, "final_query": None},
        "answer": "No hay sesión agéntica persistente para reanudar.",
        "sources": [],
    }


def converse(
    question: str,
    *,
    top_k: Optional[int] = None,
    source: Optional[str] = None,
    history: Optional[list[dict[str, str]]] = None,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    """Compatibilidad con el contrato existente de ``rag_converse``.

    Cuando el modo agéntico está deshabilitado, responde directamente (degradación
    elegante del juez). Cuando está habilitado, ejecuta el bucle agéntico.
    """
    settings = get_settings()
    history = history or []
    if not settings.agentic_enabled:
        result = _default_answer(question, top_k=top_k, source=source)
        result.update(
            {
                "session_id": session_id,
                "history": [*history, {"role": "user", "content": question}],
                "agentic": {"enabled": False, "steps": 1},
            }
        )
        return result

    return rag_answer_agentic(
        question,
        top_k=top_k,
        source=source,
        session_id=session_id,
        history=history,
    )
