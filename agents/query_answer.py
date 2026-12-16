"""Ask a question to the MCP RAG Tool and get an answer.

Usage (CLI):
    python -m agents.query_answer "¿Qué dice el documento sobre IA?"

Or import:
    from agents.query_answer import answer_question
"""

import sys

import requests

from ._auth import authorized_headers


def answer_question(question: str, top_k: int | None = None, source: str | None = None) -> dict:
    """Call POST /answer with the given question.

    Args:
        question: The question to ask.
        top_k: Number of top chunks to consider (default: None, uses config).
        source: Optional source filter.

    Returns:
        dict with answer, sources, and metrics.
    """
    base_url = "http://localhost:8000"
    payload = {"question": question}
    if top_k is not None:
        payload["top_k"] = top_k
    if source:
        payload["source"] = source

    resp = requests.post(
        f"{base_url}/answer",
        headers=authorized_headers(),
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("❌ Uso: python -m agents.query_answer <pregunta> [top_k]")
        print("   Ejemplo: python -m agents.query_answer '¿Qué dice el manual sobre RAG?'")
        print("   Ejemplo: python -m agents.query_answer '¿Qué dice el manual sobre RAG?' 5")
        sys.exit(1)

    question = sys.argv[1]
    top_k = None
    if len(sys.argv) >= 3:
        try:
            top_k = int(sys.argv[2])
        except ValueError:
            print("⚠️  top_k debe ser un número entero. Se usará el valor por defecto.")
            top_k = None

    print(f"❓ Pregunta: {question}")
    if top_k:
        print(f"🔢 top_k: {top_k}")

    try:
        result = answer_question(question, top_k=top_k)
        print("\n✅ Respuesta:")
        print(f"   {result.get('answer', 'N/A')}")

        sources = result.get("sources", [])
        if sources:
            print(f"\n📄 Fuentes ({len(sources)}):")
            for i, s in enumerate(sources[:3], 1):  # show first 3
                src = s.get("source", "desconocido")
                score = s.get("score", "N/A")
                print(f"   {i}. {src}: score={score:.2f}")

        metrics = result.get("metrics", {})
        if metrics:
            print("\n📊 Métricas principales:")
            for k, v in metrics.items():
                if k in ("cost_usd", "tokens", "latency_ms"):
                    print(f"   {k}: {v}")

    except requests.RequestException as e:
        print(f"❌ Error al obtener respuesta: {e}")
        print("   Asegúrate de que el servidor esté corriendo y la clave API sea válida.")
        sys.exit(1)


if __name__ == "__main__":
    main()
