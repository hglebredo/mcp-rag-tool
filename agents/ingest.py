"""Ingest a source document or URL into the MCP RAG Tool.

Usage (CLI):
    python -m agents.ingest data/sources/manual.pdf

Or import:
    from agents.ingest import ingest_source
"""

import sys
import os
from pathlib import Path
import requests
from ._auth import authorized_headers, get_api_key


def ingest_source(source: str) -> dict:
    """Call POST /ingest with the given source string.

    Args:
        source: Path to file (PDF, DOCX, TXT, etc.) or URL string.

    Returns:
        dict with ingestion result.
    """
    base_url = "http://localhost:8000"
    resp = requests.post(
        f"{base_url}/ingest",
        headers=authorized_headers(),
        json={"source": source},
    )
    resp.raise_for_status()
    return resp.json()


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("❌ Uso: python -m agents.ingest <ruta_o_url>")
        print("   Ejemplo: python -m agents.ingest data/sources/manual.pdf")
        print("   Ejemplo: python -m agents.ingest https://example.com")
        sys.exit(1)

    source = sys.argv[1]
    print(f"📥 Enviando fuente: {source}")

    try:
        result = ingest_source(source)
        print("✅ Ingestión completada:")
        print(f"   - Status: {result.get('status', 'desconocido')}")
        if "source" in result:
            print(f"   - Fuente: {result['source']}")
        if "chunks" in result:
            print(f"   - Chunks indexados: {result['chunks']}")
    except Exception as e:
        print(f"❌ Error durante la ingestión: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()