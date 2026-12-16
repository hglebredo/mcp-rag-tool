"""Comprueba que las métricas RAG de un dataset pasan un umbral.

Diseñado para ejecutarse en CI. Devuelve código de salida distinto de 0 si
cualquier métrica media está por debajo del umbral, lo que permite detener
un despliegue cuando la calidad del índice degrada.

La evaluación y el resumen se reusan de ``scripts.evaluate_rag``
(``load_dataset`` / ``run_items``) para no duplicar la lógica.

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
    parser = argparse.ArgumentParser(description="Valida métricas RAG contra umbrales (para CI).")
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
        "--top-k", type=int, default=None, help="Chunks por consulta (default: RAG_DEFAULT_TOP_K)."
    )
    parser.add_argument(
        "--agentic", action="store_true", help="Usar el bucle agéntico para generar respuestas."
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Guardar resultados en PostgreSQL (tabla rag_eval_runs).",
    )
    args = parser.parse_args()

    from scripts.evaluate_rag import load_dataset, run_items

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset no encontrado: {dataset_path}", file=sys.stderr)
        return 2

    items = load_dataset(dataset_path)
    if not items:
        print("Dataset vacío.", file=sys.stderr)
        return 2

    rows, summary = run_items(
        items,
        top_k=args.top_k,
        agentic=args.agentic,
    )

    cp = summary["avg_context_precision"]
    faith = summary["avg_faithfulness"]

    print(
        f"total={len(rows)} ok={summary['ok']} errors={summary['errors']} "
        f"context_precision={cp:.4f} faithfulness={faith:.4f}"
    )

    if args.store:
        from rag_agent_tool.evaluation.store import save_eval_run

        ok = [r for r in rows if "error" not in r]
        save_eval_run(
            dataset=args.dataset,
            top_k=args.top_k,
            agentic=args.agentic,
            summary=summary,
            rows=ok,
        )

    failures: list[str] = []
    if cp < args.min_precision:
        failures.append(f"context_precision {cp:.4f} < {args.min_precision}")
    if faith < args.min_faithfulness:
        failures.append(f"faithfulness {faith:.4f} < {args.min_faithfulness}")
    if summary["errors"]:
        failures.append(f"{summary['errors']} preguntas con error de ejecución")

    if failures:
        print("UMBRAL NO CUMPLIDO:", "; ".join(failures), file=sys.stderr)
        return 1
    print("Umbrales cumplidos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
