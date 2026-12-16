"""Script CLI para evaluar el RAG contra un dataset dorado.

Formato del dataset (JSONL, una entrada por línea)::

    {"question": "¿Cuánto cuesta la laptop?", "expected_sources": ["pricing.pdf"]}
    {"question": "¿Política de devoluciones?"}

Cada línea genera una evaluación con ``rag_agent_tool.evaluation.metrics.evaluate_question``
y puede guardarse en la tabla ``rag_eval_runs`` de PostgreSQL (``--store``).

Este módulo también expone la lógica compartida (``evaluate_item``,
``summarize``, ``run_items``) para que ``check_eval_threshold.py`` pueda
reutilizarla sin duplicar el bucle de evaluación.

Uso::

    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl
    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl --store --top-k 5
    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl --agentic --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Permitir ejecutar desde el raíz del proyecto sin instalar el paquete.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_dataset(path: Path) -> list[dict]:
    items: list[dict] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Línea {i}: JSON inválido: {exc}") from exc
        if "question" not in obj:
            raise ValueError(f"Línea {i}: falta la clave 'question'")
        items.append(obj)
    return items


# ---------------------------------------------------------------------------
# Lógica compartida de evaluación (usada también por check_eval_threshold)
# ---------------------------------------------------------------------------


def evaluate_item(
    item: dict,
    *,
    top_k: int | None = None,
    agentic: bool = False,
    source: str | None = None,
) -> dict:
    """Evalúa un item del dataset (bucle agéntico o pipeline simple)."""
    question = item["question"]
    if agentic:
        from rag_agent_tool.agent.agentic import rag_answer_agentic
        from rag_agent_tool.evaluation.metrics import evaluate_answer
        from rag_agent_tool.retrieval.retrieve import retrieve

        result = rag_answer_agentic(question, top_k=top_k, source=source)
        # Recuperar los chunks para evaluar el contexto de la respuesta.
        chunks = retrieve(question, top_k=top_k, source=source)
        metrics = evaluate_answer(question, result.get("answer", ""), chunks)
        result["metrics"] = metrics
    else:
        from rag_agent_tool.evaluation.metrics import evaluate_question

        result = evaluate_question(question, top_k=top_k, source=source)
    result["question"] = question
    result["expected_sources"] = item.get("expected_sources")
    return result


def _avg(scores: list[float]) -> float:
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def summarize(
    rows: list[dict],
    *,
    dataset: str,
    top_k: int | None,
    agentic: bool,
) -> dict:
    ok = [r for r in rows if "error" not in r]
    cp_scores = [r["metrics"]["context_precision"]["score"] for r in ok if "metrics" in r]
    faith_scores = [r["metrics"]["faithfulness"]["score"] for r in ok if "metrics" in r]
    return {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "top_k": top_k,
        "agentic": agentic,
        "total": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "avg_context_precision": _avg(cp_scores),
        "avg_faithfulness": _avg(faith_scores),
    }


def run_items(
    items: list[dict],
    *,
    top_k: int | None = None,
    agentic: bool = False,
    source: str | None = None,
    progress: Callable[[int, dict], None] | None = None,
) -> tuple[list[dict], dict]:
    """Ejecuta todos los items y resume.

    ``progress(idx, item)`` se invoca antes de cada item (para trazar el
    progreso en CLI). Los items que lanzan se registran como ``{"error": ...}``.
    """
    rows: list[dict] = []
    for idx, item in enumerate(items, 1):
        if progress is not None:
            progress(idx, item)
        try:
            rows.append(evaluate_item(item, top_k=top_k, agentic=agentic, source=source))
        except Exception as exc:  # noqa: BLE001 - se registra por item
            rows.append({"question": item["question"], "error": str(exc)})
    summary = summarize(rows, dataset="", top_k=top_k, agentic=agentic)
    return rows, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Evalúa el RAG contra un dataset JSONL.")
    parser.add_argument("--dataset", required=True, help="Ruta al archivo JSONL.")
    parser.add_argument(
        "--top-k", type=int, default=None, help="Chunks por consulta (default: RAG_DEFAULT_TOP_K)."
    )
    parser.add_argument(
        "--agentic", action="store_true", help="Usar el bucle agéntico para generar respuestas."
    )
    parser.add_argument("--source", default=None, help="Filtrar por una fuente concreta.")
    parser.add_argument(
        "--store",
        action="store_true",
        help="Guardar resultados en PostgreSQL (tabla rag_eval_runs).",
    )
    parser.add_argument(
        "--output", default=None, help="Escribir resultados completos a este archivo JSON."
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset no encontrado: {dataset_path}", file=sys.stderr)
        return 2

    items = load_dataset(dataset_path)
    if not items:
        print("Dataset vacío.", file=sys.stderr)
        return 2

    def progress(idx: int, item: dict) -> None:
        print(f"[{idx}/{len(items)}] {item['question'][:80]}")

    rows, summary = run_items(
        items,
        top_k=args.top_k,
        agentic=args.agentic,
        source=args.source,
        progress=progress,
    )
    summary["dataset"] = str(dataset_path)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    ok = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]

    if args.store:
        from rag_agent_tool.evaluation.store import save_eval_run

        run_id = save_eval_run(
            dataset=str(dataset_path),
            top_k=args.top_k,
            agentic=args.agentic,
            summary=summary,
            rows=ok,
        )
        print(f"Guardado en BD: run_id={run_id}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = {"summary": summary, "results": rows}
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Resultados escritos en: {out_path}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
