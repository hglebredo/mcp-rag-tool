"""Comprueba que las métricas RAG de un dataset pasan un umbral.

Diseñado para ejecutarse en CI. Devuelve código de salida distinto de 0 si
cualquier métrica media está por debajo del umbral, lo que permite detener
un despliegue cuando la calidad del índice degrada.

Uso::

    python scripts/check_eval_threshold.py --dataset data/eval_dataset.jsonl
    python scripts/check_eval_threshold.py --dataset data/eval_dataset.jsonl \
        --min-faithfulness 0.8 --min-precision 0.6
    python scripts/check_eval_threshold.py --dataset data/eval_dataset.jsonl --store
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Valida métricas RAG contra umbrales (para CI)."
    )
    parser.add_argument("--dataset", required=True, help="Archivo JSONL de evaluación")
    parser.add_argument(
        "--min-faithfulness",
        type=float,
        default=0.7,
        help="Umbral mínimo de Faithfulness medio (default: 0.7).",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=0.5,
        help="Umbral mínimo de Context Precision medio (default: 0.5).",
    )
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
        "--store",
        action="store_true",
        help="Guardar resultados en PostgreSQL (tabla rag_eval_runs).",
    )
    args = parser.parse_args()

    from scripts.evaluate_rag import load_dataset

    items = load_dataset(Path(args.dataset))
    if not items:
        print("Dataset vacío.", file=sys.stderr)
        return 2

    from rag_agent_tool.evaluation.metrics import evaluate_answer, evaluate_question
    from rag_agent_tool.retrieval.retrieve import retrieve

    rows: list[dict] = []
    for item in items:
        question = item["question"]
        try:
            if args.agentic:
                from rag_agent_tool.agent.agentic import rag_answer_agentic

                chunks = retrieve(question, top_k=args.top_k)
                result = rag_answer_agentic(question, top_k=args.top_k)
                metrics = evaluate_answer(question, result.get("answer", ""), chunks)
                result["metrics"] = metrics
            else:
                result = evaluate_question(question, top_k=args.top_k)
            result["question"] = question
            rows.append(result)
        except Exception as exc:  # noqa: BLE001
            rows.append({"question": question, "error": str(exc)})

    ok = [r for r in rows if "error" not in r]
    errors = [r for r in rows if "error" in r]

    def avg(scores: list[float]) -> float:
        return sum(scores) / len(scores) if scores else 0.0

    cp = avg([r["metrics"]["context_precision"]["score"] for r in ok])
    faith = avg([r["metrics"]["faithfulness"]["score"] for r in ok])

    print(
        f"total={len(rows)} ok={len(ok)} errors={len(errors)} "
        f"context_precision={cp:.4f} faithfulness={faith:.4f}"
    )

    if args.store:
        from rag_agent_tool.evaluation.store import save_eval_run

        save_eval_run(
            dataset=args.dataset,
            top_k=args.top_k,
            agentic=args.agentic,
            summary={
                "total": len(rows),
                "ok": len(ok),
                "errors": len(errors),
                "avg_context_precision": cp,
                "avg_faithfulness": faith,
            },
            rows=ok,
        )

    failures: list[str] = []
    if cp < args.min_precision:
        failures.append(f"context_precision {cp:.4f} < {args.min_precision}")
    if faith < args.min_faithfulness:
        failures.append(f"faithfulness {faith:.4f} < {args.min_faithfulness}")
    if errors:
        failures.append(f"{len(errors)} preguntas con error de ejecución")

    if failures:
        print("UMBRAL NO CUMPLIDO:", "; ".join(failures), file=sys.stderr)
        return 1
    print("Umbrales cumplidos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
