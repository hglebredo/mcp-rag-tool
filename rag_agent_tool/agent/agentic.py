"""Modo agéntico opcional (retrieve → grade → rewrite).

Implementa el bucle ``retrieve → grade → (rewrite → retrieve)* → answer`` con
límite de pasos y degradación elegante. Tanto ``chat_completion`` como las
funciones de retrieve/grade/rewrite/answer son inyectables para probar el
bucle sin red ni base de datos.

Funciones públicas:
- ``rag_answer_agentic``: entrada principal del modo agéntico.
- ``resume_agentic``: reanuda (o reporta) una sesión agéntica.
- ``converse``: compatibilidad con el contrato existente de ``rag_converse``.

Con ``hitl=True`` (o ``RAG_AGENTIC_HITL=true``) el bucle pausa antes de
generar la respuesta: devuelve un ``PendingApproval`` serializable y la
respuesta solo se genera tras ``resume_agentic(state, decision)``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from config.settings import get_settings
from db import session_set as _session_set
from rag_agent_tool.agent.hitl import HitlAction, HumanDecision, PendingApproval
from rag_agent_tool.generation.generation import Generator as _default_generator
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.retrieve import retrieve as _default_retrieve
from rag_agent_tool.utils.llm import chat_completion as _default_chat

logger = get_logger(__name__)

# Respuesta canónica del generador cuando el contexto no responde la pregunta.
_INSUFFICIENT_TEXT = "No encontré información suficiente en las fuentes para responder."

# Categorías de transitoriedad para degradar según la causa, no por texto.
class TransientKind:
    NO_EVIDENCE = "no_evidence"   # el contexto no responde la pregunta
    RATE_LIMIT = "rate_limit"    # 429 / rate limit: reintentar
    SERVER = "server"            # 5xx: reintentar
    TIMEOUT = "timeout"          # límite de tiempo: reintentar
    INVALID = "invalid"          # argumento/JSON inválido: no reintentar


def classify_transient(exc: Exception) -> TransientKind:
    """Clasifica un error de transporte en una causa de degradación.

    La detección se basa en el *tipo* de excepción y en marcadores del mensaje
    (no en una comparación literal de texto), así que tolera variantes de
    redacción de los proveedores.
    """
    from rag_agent_tool.utils.retry import TRANSIENT_MARKERS, is_transient

    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return TransientKind.INVALID
    if isinstance(exc, TimeoutError):
        return TransientKind.TIMEOUT
    if is_transient(exc):
        if any(m in str(exc).lower() for m in ("503", "502", "500")):
            return TransientKind.SERVER
        return TransientKind.RATE_LIMIT
    return TransientKind.NO_EVIDENCE


def _history_with_answer(
    history: list[dict[str, str]] | None,
    question: str,
    answer_text: str,
) -> list[dict[str, str]]:
    """Añade el turno usuario/asistente al historial previo."""
    turns = list(history or [])
    if question:
        turns.append({"role": "user", "content": question})
    turns.append({"role": "assistant", "content": answer_text})
    return turns


def _persist_session(session_id: str | None, turns: list[dict[str, str]]) -> None:
    """Persiste los turnos si RAG_SESSION_ENABLED=true. Nunca rompe la respuesta."""
    if not session_id:
        return
    settings = get_settings()
    if not getattr(settings, "session_enabled", False):
        return
    max_turns = int(getattr(settings, "session_max_turns", 0) or 0)
    trimmed = turns[-max_turns:] if max_turns > 0 else turns
    try:
        _session_set(session_id, trimmed)
    except Exception as exc:  # noqa: BLE001 - la sesión es best-effort
        logger.warning(
            "session.persist_failed",
            extra={
                "session_id": session_id,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )


# ── Juez y reescritura ─────────────────────────────────────────────────

def _grade(
    answer_text: str,
    *,
    grade_fn: Optional[Callable[[str], bool]] = None,
) -> bool:
    """Devuelve True si la respuesta es insuficiente (debe seguir el bucle)."""
    if grade_fn is not None:
        return grade_fn(answer_text)
    return _INSUFFICIENT_TEXT in answer_text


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
    hitl: bool | None = None,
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
        hitl: Pausa antes de generar (usa RAG_AGENTIC_HITL si se omite).

    Returns:
        dict con `answer`, `sources`, `context_chunks`, `model`, `temperature`,
        `agentic` (enabled, steps, final_query) e `history`.
        Con ``hitl=True`` el bucle pausa: devuelve ``pending_approval`` y
        un ``PendingApproval`` serializable en ``pending``; la respuesta solo
        se genera tras ``resume_agentic(state, decision)``.
    """
    settings = get_settings()
    history = history or []
    steps_limit = max(1, max_steps if max_steps is not None else settings.agentic_max_steps)
    hitl_on = settings.agentic_hitl if hitl is None else hitl

    retrieve = retrieve_fn or _default_retrieve
    answer = answer_fn or _default_generator().answer

    current_question = question
    last_result: Optional[dict[str, Any]] = None
    steps: list[dict[str, Any]] = []
    proposed_chunks: list[dict[str, Any]] = []

    for step in range(1, steps_limit + 1):
        chunks = retrieve(current_question, top_k=top_k, source=source)
        steps.append(
            {
                "step": "retrieve",
                "attempt": step,
                "query": current_question,
                "chunks": len(chunks),
            }
        )
        for chunk in chunks:
            if chunk not in proposed_chunks:
                proposed_chunks.append(chunk)
        if hitl_on:
            # HITL: pausa antes de generar la respuesta; no se llama a answer().
            break
        last_result = answer(
            current_question, top_k=top_k, source=source, chunks=chunks
        )
        answer_text = last_result.get("answer", "")
        insufficient = _grade(answer_text, grade_fn=grade_fn)

        if not insufficient or step == steps_limit:
            final_history = _history_with_answer(history, question, answer_text)
            final = {
                "session_id": session_id,
                "history": final_history,
                "agentic": {
                    "enabled": True,
                    "steps": step,
                    "final_query": current_question,
                    "degraded": insufficient and step == steps_limit,
                    "message": _INSUFFICIENT_TEXT
                    if insufficient and step == steps_limit
                    else None,
                },
            }
            last_result.update(final)
            _persist_session(session_id, final_history)
            return last_result

        current_question = _rewrite_query(
            question, answer_text, rewrite_fn=rewrite_fn, chat_fn=chat_fn
        )
        logger.info(
            "agentic.rewrite",
            extra={"step": step, "query": current_question},
        )

    if hitl_on:
        # HITL: pausa antes de generar la respuesta final.
        pending = PendingApproval(
            action=HitlAction.ANSWER,
            session_id=session_id,
            question=question,
            query=current_question,
            source=source,
            top_k=top_k,
            chunks=proposed_chunks,
            steps=steps,
            history=history,
        )
        return {
            "agentic": True,
            "pending_approval": True,
            "approved": None,
            "answer": None,
            "question": question,
            "query": current_question,
            "retrieval_steps": sum(1 for s in steps if s.get("step") == "retrieve"),
            "steps": steps,
            "proposed_chunks": proposed_chunks,
            "pending": pending.to_dict(),
            "session_id": session_id,
            "session": history,
        }

    # Degradación: el bucle agotó los pasos sin converger. Se devuelve una
    # respuesta honesta en lugar de asumir que algo falló (el assert anterior
    # era una salvaguarda de desarrollo que rompería en producción).
    degraded_result = dict(last_result)
    degraded_result["agentic"] = {
        **(degraded_result.get("agentic") or {}),
        "degraded": True,
        "message": _INSUFFICIENT_TEXT,
    }
    if degraded_result.get("answer"):
        degraded_result["answer"] = _INSUFFICIENT_TEXT
    return degraded_result


def resume_agentic(
    pending: PendingApproval | dict[str, Any] | str,
    decision: HumanDecision | dict[str, Any] | None = None,
    *,
    answer_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Reanuda una acción pausada (HITL) con la decisión humana.

    - ``approved=True``: genera con ``edited_chunks`` o con los chunks
      propuestos; si ``edited_answer`` está presente, no se llama al LLM.
    - ``approved=False``: no se genera; se devuelve rechazo con la traza.
    - Si ``pending`` es un ``str`` (legado), no hay sesión persistente y se
      devuelve el estado conocido.
    """
    if isinstance(pending, str):
        return {
            "session_id": pending,
            "resumed": False,
            "history": [],
            "agentic": {"enabled": True, "steps": 0, "final_query": None},
            "answer": "No hay sesión agéntica persistente para reanudar.",
            "sources": [],
        }
    if isinstance(pending, dict):
        pending = PendingApproval.from_dict(pending)
    if isinstance(decision, dict):
        decision = HumanDecision.from_dict(decision)
    if decision is None:
        raise ValueError("Se requiere una decisión (HumanDecision) para reanudar")

    question = pending.question or ""
    retrieval_steps = sum(1 for s in pending.steps if s.get("step") == "retrieve")
    base = {
        "agentic": True,
        "session_id": pending.session_id,
        "question": question,
        "query": pending.query,
        "approved": decision.approved,
        "note": decision.note,
        "retrieval_steps": retrieval_steps,
        "steps": pending.steps,
        "history": list(pending.history or []),
    }

    if not decision.approved:
        return {**base, "answer": None, "rejected": True}

    updated_history = _history_with_answer(
        pending.history, question, decision.edited_answer or ""
    )
    if decision.edited_answer is not None:
        chunks = (
            decision.edited_chunks if decision.edited_chunks is not None else pending.chunks
        )
        _persist_session(pending.session_id, updated_history)
        return {
            **base,
            "answer": decision.edited_answer,
            "history": updated_history,
            "session": updated_history,
            "rejected": False,
            "sources": sorted({c.get("source", "") for c in chunks if c.get("source")}),
            "context_chunks": len(chunks),
            "edited_answer": True,
        }

    chunks = decision.edited_chunks if decision.edited_chunks is not None else pending.chunks
    answer = answer_fn or _default_generator().answer
    result = answer(question, top_k=pending.top_k, source=pending.source, chunks=chunks)
    updated_history = _history_with_answer(
        pending.history, question, result.get("answer", "")
    )
    _persist_session(pending.session_id, updated_history)
    result = {**result, **base, "rejected": False}
    result["history"] = updated_history
    result["session"] = updated_history
    return result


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
        result = _default_generator().answer(question, top_k=top_k, source=source)
        turns = _history_with_answer(history, question, result.get("answer", ""))
        result.update(
            {
                "session_id": session_id,
                "history": turns,
                "agentic": {"enabled": False, "steps": 1},
            }
        )
        _persist_session(session_id, turns)
        return result

    return rag_answer_agentic(
        question,
        top_k=top_k,
        source=source,
        session_id=session_id,
        history=history,
    )