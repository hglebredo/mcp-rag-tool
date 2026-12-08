"""Repositorio de sesiones persistentes.

Proviene ``session_set`` / ``session_get`` / ``session_stats``
sobre la tabla ``sessions`` usando el ``session_scope`` de ``db.engine``.
No importa de ``db.session`` para evitar circular imports con los tests.
"""

from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy import func, select

from db.engine import session_scope
from db.models import SessionState


def session_set(session_id: str, turns: List[Dict[str, Any]]) -> None:
    """Guarda o reemplaza los turnos de una sesión (upsert atómico)."""
    stmt = (
        SessionState.__table__.insert()
        .values(session_id=session_id, state={"turns": list(turns)})
    )
    with session_scope() as s:
        s.execute(stmt)


def session_get(session_id: str) -> List[Dict[str, Any]] | None:
    """Devuelve los turnos de una sesión, o ``None`` si no existe."""
    with session_scope() as s:
        row = s.execute(
            select(SessionState).where(SessionState.session_id == session_id)
        ).scalar_one_or_none()
        if row is None:
            return None
        state = row.state if isinstance(row.state, dict) else {}
    return list(state.get("turns", []))


def session_stats() -> Dict[str, Any]:
    """Estadísticas globales de sesiones: activas y turnos totales."""
    with session_scope() as s:
        total = s.execute(select(func.count()).select_from(SessionState)).scalar_one()
        rows = s.execute(select(SessionState)).scalars().all()
        total_turns = sum(
            len(row.state.get("turns", [])) if isinstance(row.state, dict) else 0
            for row in rows
        )
    return {"active_sessions": int(total or 0), "total_turns": int(total_turns)}