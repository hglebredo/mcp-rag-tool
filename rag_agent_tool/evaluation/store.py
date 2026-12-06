"""Persistencia de ejecuciones de evaluación en PostgreSQL.

Crea la tabla ``rag_eval_runs`` (una vez) y guarda un resumen + filas por
pregunta. Permite comparar scores entre versiones del índice o configuraciones.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase

from db.session import get_engine, get_sessionmaker


class EvalBase(DeclarativeBase):
    pass


class RagEvalRun(EvalBase):
    __tablename__ = "rag_eval_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_at = Column(DateTime(timezone=True), nullable=False)
    dataset = Column(String(255), nullable=False)
    top_k = Column(Integer, nullable=True)
    agentic = Column(Integer, nullable=False, default=0)
    total = Column(Integer, nullable=False)
    ok = Column(Integer, nullable=False)
    errors = Column(Integer, nullable=False)
    avg_context_precision = Column(Float, nullable=False)
    avg_recall = Column(Float, nullable=False, default=0.0)
    avg_faithfulness = Column(Float, nullable=False)
    avg_answer_relevance = Column(Float, nullable=False, default=0.0)
    avg_hallucination_count = Column(Integer, nullable=False, default=0)
    details_json = Column(Text, nullable=False)


def _ensure_eval_tables() -> None:
    engine = get_engine()
    RagEvalRun.__table__.create(engine, checkfirst=True)


def save_eval_run(
    *,
    dataset: str,
    top_k: int | None,
    agentic: bool,
    summary: dict,
    rows: list[dict],
) -> int:
    """Guarda una ejecución y devuelve su ``id``."""

    _ensure_eval_tables()
    session = get_sessionmaker()()
    try:
        run = RagEvalRun(
            run_at=datetime.now(timezone.utc),
            dataset=dataset,
            top_k=top_k,
            agentic=1 if agentic else 0,
            total=int(summary.get("total", 0)),
            ok=int(summary.get("ok", 0)),
            errors=int(summary.get("errors", 0)),
            avg_context_precision=float(summary.get("avg_context_precision", 0.0)),
            avg_recall=float(summary.get("avg_recall", 0.0)),
            avg_faithfulness=float(summary.get("avg_faithfulness", 0.0)),
            avg_answer_relevance=float(summary.get("avg_answer_relevance", 0.0)),
            avg_hallucination_count=int(summary.get("avg_hallucination_count", 0)),
            details_json=json.dumps(rows, ensure_ascii=False),
        )
        session.add(run)
        session.commit()
        return int(run.id)
    finally:
        session.close()


def list_recent_runs(limit: int = 10) -> list[dict]:
    """Lista las ejecuciones más recientes (sin el JSON de detalles)."""

    _ensure_eval_tables()
    session = get_sessionmaker()()
    try:
        rows = (
            session.query(RagEvalRun)
            .order_by(RagEvalRun.id.desc())
            .limit(max(int(limit), 1))
            .all()
        )
        return [
            {
                "id": r.id,
                "run_at": r.run_at.isoformat() if r.run_at else None,
                "dataset": r.dataset,
                "top_k": r.top_k,
                "agentic": bool(r.agentic),
                "avg_context_precision": r.avg_context_precision,
                "avg_recall": r.avg_recall,
                "avg_faithfulness": r.avg_faithfulness,
                "avg_answer_relevance": r.avg_answer_relevance,
                "avg_hallucination_count": r.avg_hallucination_count,
                "ok": r.ok,
                "errors": r.errors,
            }
            for r in rows
        ]
    finally:
        session.close()