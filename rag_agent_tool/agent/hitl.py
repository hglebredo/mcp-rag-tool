"""Human-in-the-loop (HITL) para la capa agéntica.

Patrón *interrupt* framework-free (sin LangGraph): una acción devuelve un
`PendingApproval` serializable; una persona responde con `HumanDecision`
se reanuda. Cuando se migre a LangGraph, estos tipos mapean a
`interrupt(...)` + `Command(resume=...)` con checkpointer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class HitlAction(str, Enum):
    ANSWER = "answer"  # aprobar generación de respuesta
    REINGEST = "reingest"  # aprobar reindexado


@dataclass
class PendingApproval:
    """Estado serializable de una acción que espera aprobación humana."""

    action: HitlAction
    session_id: str | None = None
    question: str | None = None
    query: str | None = None
    source: str | None = None
    top_k: int | None = None
    chunks: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingApproval":
        return cls(
            action=HitlAction(data.get("action", HitlAction.ANSWER.value)),
            session_id=data.get("session_id"),
            question=data.get("question"),
            query=data.get("query"),
            source=data.get("source"),
            top_k=data.get("top_k"),
            chunks=list(data.get("chunks", [])),
            steps=list(data.get("steps", [])),
            history=list(data.get("history", [])),
            payload=dict(data.get("payload", {})),
        )


@dataclass
class HumanDecision:
    """Respuesta de una persona a un `PendingApproval`."""

    approved: bool
    note: str = ""
    edited_chunks: list[dict] | None = None
    edited_answer: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HumanDecision":
        return cls(
            approved=bool(data.get("approved", False)),
            note=str(data.get("note", "")),
            edited_chunks=data.get("edited_chunks"),
            edited_answer=data.get("edited_answer"),
        )
