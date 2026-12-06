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

from collections.abc import Callable
from typing import Any

from config.settings import get_settings
from rag_agent_tool.agent.hitl import HitlAction, HumanDecision, PendingApproval
from rag_agent_tool.generation.generator import Generator
from rag_agent_tool.observability import metrics as obs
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
    grade_fn: Callable[[str], bool] | None = None,
) -> bool:
    """Devuelve True si la respuesta es insuficiente (debe seguir el bucle)."""
    if grade_fn is not None:
        return grade_fn(answer_text)
    return _INSUFFICIENT_MARKER in answer_text


def _rewrite_query(
    question: str,
    previous_answer: str,
    *,
    rewrite_fn: Callable[[str, str], str] | None = None,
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


# ── Estado interno del bucle agéntico ──────────────────────────────────


class AgenticStep:
    """Un paso del bucle agéntico (retrieve o rewrite)."""

    def __init__(self, step: str, attempt: int, query: str, chunks: int) -> None:
        self.step = step
        self.attempt = attempt
        self.query = query
        self.chunks = chunks

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "attempt": self.attempt,
            "query": self.query,
            "chunks": self.chunks,
        }


class AgenticState:
    """Estado acumulado de una ejecución agéntica."""

    def __init__(
        self,
        question: str,
        session_id: str | None,
        history: list[dict[str, str]],
        steps_limit: int,
        hitl_on: bool,
        top_k: int | None,
        source: str | None,
    ) -> None:
        self.question = question
        self.session_id = session_id
        self.history = list(history)
        self.steps_limit = steps_limit
        self.hitl_on = hitl_on
        self.top_k = top_k
        self.source = source

        self.current_question = question
        self.last_result: dict[str, Any] | None = None
        self.steps: list[AgenticStep] = []
        self.proposed_chunks: list[dict[str, Any]] = []
        self.completed = False
        self.degraded = False
        self.final_query = question

    def add_retrieve_step(self, attempt: int, query: str, chunks: int) -> None:
        self.steps.append(AgenticStep("retrieve", attempt, query, chunks))

    def retrieval_count(self) -> int:
        return sum(1 for s in self.steps if s.step == "retrieve")

    def to_pending_dict(self, pending: PendingApproval) -> dict[str, Any]:
        return {
            "agentic": True,
            "pending_approval": True,
            "approved": None,
            "answer": None,
            "question": self.question,
            "query": self.current_question,
            "retrieval_steps": self.retrieval_count(),
            "steps": [s.to_dict() for s in self.steps],
            "proposed_chunks": self.proposed_chunks,
            "pending": pending.to_dict(),
            "session_id": self.session_id,
            "session": self.history,
        }

    def to_final_dict(self, last_result: dict[str, Any]) -> dict[str, Any]:
        final = {
            "session_id": self.session_id,
            "history": [
                *self.history,
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": self.last_result.get("answer", "")},
            ],
            "agentic": {
                "enabled": True,
                "steps": self.steps[-1].attempt if self.steps else 0,
                "final_query": self.final_query,
                "degraded": self.degraded,
            },
        }
        last_result.update(final)
        return last_result


# ── API pública ────────────────────────────────────────────────────────


def rag_answer_agentic(
    question: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    max_steps: int | None = None,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    answer_fn: Callable[..., dict[str, Any]] | None = None,
    grade_fn: Callable[[str], bool] | None = None,
    rewrite_fn: Callable[[str, str], str] | None = None,
    chat_fn: Callable[[list[dict[str, str]]], str] = _default_chat,
    session_id: str | None = None,
    history: list[dict[str, str]] | None = None,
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
    steps_limit = max(
        1, max_steps if max_steps is not None else settings.agentic_max_steps
    )
    hitl_on = settings.agentic_hitl if hitl is None else hitl

    retrieve = retrieve_fn or _default_retrieve
    answer = answer_fn or Generator().answer

    state = AgenticState(
        question=question,
        session_id=session_id,
        history=history,
        steps_limit=steps_limit,
        hitl_on=hitl_on,
        top_k=top_k,
        source=source,
    )

    for attempt in range(1, steps_limit + 1):
        chunks = retrieve(state.current_question, top_k=top_k, source=source)
        state.add_retrieve_step(attempt, state.current_question, len(chunks))
        for chunk in chunks:
            if chunk not in state.proposed_chunks:
                state.proposed_chunks.append(chunk)

        if hitl_on:
            # HITL: pausa antes de generar la respuesta; no se llama a answer().
            obs.record_degraded("agentic", "hitl_pending")
            pending = PendingApproval(
                action=HitlAction.ANSWER,
                question=state.question,
                query=state.current_question,
                source=state.source,
                top_k=state.top_k,
                chunks=state.proposed_chunks,
                steps=[s.to_dict() for s in state.steps],
                history=state.history,
            )
            return state.to_pending_dict(pending)

        state.last_result = answer(
            state.current_question, top_k=top_k, source=source, chunks=chunks
        )
        answer_text = state.last_result.get("answer", "")
        insufficient = _grade(answer_text, grade_fn=grade_fn)

        if not insufficient or attempt == steps_limit:
            state.completed = True
            state.degraded = insufficient and attempt == steps_limit
            state.final_query = state.current_question
            if state.degraded:
                obs.record_degraded("agentic", "steps_limit_reached")
            return state.to_final_dict(state.last_result)

        state.current_question = _rewrite_query(
            state.question, answer_text, rewrite_fn=rewrite_fn, chat_fn=chat_fn
        )
        logger.info(
            "agentic.rewrite",
            extra={"step": attempt, "query": state.current_question},
        )

    # Salvaguarda: nunca se sale del bucle sin devolver.
    assert state.last_result is not None
    return state.to_final_dict(state.last_result)


def resume_agentic(
    pending: PendingApproval | dict[str, Any] | str,
    decision: HumanDecision | dict[str, Any] | None = None,
    *,
    answer_fn: Callable[..., dict[str, Any]] | None = None,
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
        "question": question,
        "query": pending.query,
        "approved": decision.approved,
        "note": decision.note,
        "retrieval_steps": retrieval_steps,
        "steps": pending.steps,
        "history": list(pending.history or []),
    }

    if not decision.approved:
        obs.record_degraded("agentic", "hitl_rejected")
        return {**base, "answer": None, "rejected": True}

    if decision.edited_answer is not None:
        chunks = (
            decision.edited_chunks
            if decision.edited_chunks is not None
            else pending.chunks
        )
        return {
            **base,
            "answer": decision.edited_answer,
            "rejected": False,
            "sources": sorted({c.get("source", "") for c in chunks if c.get("source")}),
            "context_chunks": len(chunks),
            "edited_answer": True,
        }

    chunks = (
        decision.edited_chunks if decision.edited_chunks is not None else pending.chunks
    )
    answer = answer_fn or Generator().answer
    updated_history = list(pending.history or [])
    if question:
        updated_history.append({"role": "user", "content": question})
    result = answer(question, top_k=pending.top_k, source=pending.source, chunks=chunks)
    updated_history.append({"role": "assistant", "content": result.get("answer", "")})
    result = {**result, **base, "rejected": False}
    result["history"] = updated_history
    result["session"] = updated_history
    return result


def converse(
    question: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    history: list[dict[str, str]] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Compatibilidad con el contrato existente de ``rag_converse``.

    Cuando el modo agéntico está deshabilitado, responde directamente (degradación
    elegante del juez). Cuando está habilitado, ejecuta el bucle agéntico.
    """
    settings = get_settings()
    history = history or []
    if not settings.agentic_enabled:
        result = Generator().answer(question, top_k=top_k, source=source)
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
