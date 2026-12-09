"""Persistencia de rag_eval_runs: creación y guardado de ejecuciones.

Prueba que `save_eval_run` guarda una ejecución y devuelve su ``id``, y que
la tabla `rag_eval_runs` está registrada en `Base.metadata` tras la unificación.
Sin BD real: se fenta `get_sessionmaker` y se inspeccionan las llamadas.
"""

from __future__ import annotations

import json

import rag_agent_tool.evaluation.store as store_mod
from rag_agent_tool.evaluation.store import RagEvalRun, save_eval_run
from tests.fakes import FakeSession, install_fake_sessionmaker


def test_save_eval_run_returns_id_and_stores_run(monkeypatch):
    session = install_fake_sessionmaker(
        monkeypatch, FakeSession(), store_mod, "_ensure_eval_tables"
    )

    run_id = save_eval_run(
        dataset="ds-manual",
        top_k=5,
        agentic=False,
        summary={"total": 3, "ok": 2, "errors": 1},
        rows=[
            {"question": "q1", "relevance": 1.0, "faithfulness": 1.0},
            {"question": "q2", "relevance": 0.0, "faithfulness": 0.0},
            {"question": "q3", "relevance": 0.0, "faithfulness": 0.0},
        ],
    )

    assert run_id == 1
    assert len(session.added) == 1
    run = session.added[0]
    assert run.dataset == "ds-manual"
    assert run.top_k == 5
    assert run.agentic == 0
    assert run.total == 3 and run.ok == 2 and run.errors == 1


def test_save_eval_run_serializes_rows_to_json(monkeypatch):
    session = install_fake_sessionmaker(
        monkeypatch, FakeSession(), store_mod, "_ensure_eval_tables"
    )

    save_eval_run(
        dataset="ds",
        top_k=3,
        agentic=True,
        summary={"total": 1, "ok": 1, "errors": 0},
        rows=[{"question": "q1", "relevance": 1.0}],
    )

    run = session.added[0]
    assert run.details_json == json.dumps(
        [{"question": "q1", "relevance": 1.0}], ensure_ascii=False
    )


def test_eval_run_model_is_registered_in_base_metadata():
    assert RagEvalRun.__table__.name == "rag_eval_runs"
    # Tras la unificación, rag_eval_runs forma parte de Base.metadata.
    from db.models import Base

    assert RagEvalRun.__table__.name in Base.metadata.tables
