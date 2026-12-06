"""Script CLI para evaluar el RAG contra un dataset dorado.

Formato del dataset (JSONL, una entrada por línea)::

    {"question": "¿Cuánto cuesta la laptop?", "expected_sources": ["pricing.pdf"]}
    {"question": "¿Política de devoluciones?"}

Cada línea genera una evaluación con
``rag_agent_tool.evaluation.metrics.evaluate_question`` y puede guardarse en la
tabla ``rag_eval_runs`` de PostgreSQL (``--store``).

Uso::

    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl
    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl --store --top-k 5
    python scripts/evaluate_rag.py --dataset data/eval_dataset.jsonl --agentic \
        --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

# Permitir ejecutar desde la raíz del proyecto sin instalar el paquete.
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa el RAG contra un dataset JSONL."
    )
    parser.add_argument("--dataset", required=True, help="Ruta al archivo JSONL.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Chunks por consulta (default: RAG_DEFAULT_TOP_K).",
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="Usar el bucle agéntico para generar respuestas.",
    )
    parser.add_argument(
        "--source", default=None, help="Filtrar por una fuente concreta."
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Guardar resultados en PostgreSQL (tabla rag_eval_runs).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Escribir resultados completos a este archivo JSON.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset no encontrado: {dataset_path}", file=sys.stderr)
        return 2

    from rag_agent_tool.evaluation.metrics import evaluate_answer, evaluate_question
    from rag_agent_tool.retrieval.retrieve import retrieve

    rows: list[dict] = []
    items = load_dataset(dataset_path)
    if not items:
        print("Dataset vacío.", file=sys.stderr)
        return 2

    for idx, item in enumerate(items, 1):
        question = item["question"]
        print(f"[{idx}/{len(items)}] {question[:80]}")
        try:
            if args.agentic:
                from rag_agent_tool.agent.agentic import rag_answer_agentic

                result = rag_answer_agentic(
                    question, top_k=args.top_k, source=args.source
                )
                # Recuperar los chunks para evaluar el contexto de la respuesta.
                chunks = retrieve(question, top_k=args.top_k, source=args.source)
                metrics = evaluate_answer(question, result.get("answer", ""), chunks)
                result["metrics"] = metrics
            else:
                result = evaluate_question(
                    question, top_k=args.top_k, source=args.source
                )
            result["question"] = question
            result["expected_sources"] = item.get("expected_sources")
            rows.append(result)
        except Exception as exc:  # noqa: BLE001
            rows.append({"question": question, "error": str(exc)})

    ok = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]

    def avg(scores: list[float]) -> float:
        return round(sum(scores) / len(scores), 4) if scores else 0.0

    cp_scores = [r["metrics"]["context_precision"]["score"] for r in ok]
    faith_scores = [r["metrics"]["faithfulness"]["score"] for r in ok]
    summary = {
        "run_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "top_k": args.top_k,
        "agentic": args.agentic,
        "total": len(rows),
        "ok": len(ok),
        "errors": len(errors),
        "avg_context_precision": avg(cp_scores),
        "avg_faithfulness": avg(faith_scores),
    }

    report = {"summary": summary, "results": rows}
    print(json.dumps(summary, ensure_ascii=False, indent=2))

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
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Resultados escritos en: {out_path}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
