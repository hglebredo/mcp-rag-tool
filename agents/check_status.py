"""Check MCP RAG Tool system status via REST API.

Usage (CLI):
    python -m agents.check_status

Or import:
    from agents.check_status import check_status
"""

import sys

import requests

from ._auth import authorized_headers


def check_status() -> dict:
    """Call GET /status and return system status."""
    base_url = "http://localhost:8000"
    resp = requests.get(f"{base_url}/status", headers=authorized_headers())
    resp.raise_for_status()
    return resp.json()


def main():
    """CLI entry point."""
    print("🔍 Consultando estado del sistema MCP RAG Tool...")
    try:
        status = check_status()
        print()

        # Core status
        t = status.get("status", "desconocido")
        print(f"🟢 Status general: {t}")

        # Version
        v = status.get("version", "desconocido")
        print(f"📦 Versión: {v}")

        # Transport
        tr = status.get("transport", "desconocido")
        print(f"🚌 Transport: {tr}")

        # Tools
        tools = status.get("tools", [])
        print(f"🔧 Tools registradas: {len(tools)}")

        # Config highlights
        cfg = status.get("config", {})
        if cfg:
            print("\n⚙️  Configuración destacada:")
            for k in ("llm_model", "embedding_model", "cache_enabled", "agentic_enabled"):
                if k in cfg:
                    print(f"   - {k}: {cfg[k]}")

        # Database
        db = status.get("database", {})
        if db:
            print(f"\n🗄️  Base de datos: {db.get('configured', False)} configurado")
            if db.get("connected") is False:
                print("   ⚠️  Conexión a BD no disponible")

        print("\n✅ Estado consultado correctamente")

    except requests.RequestException as e:
        print(f"❌ Error al consultar estado: {e}")
        print("   Asegúrate de que el servidor MCP esté corriendo en http://localhost:8000")
        sys.exit(1)


if __name__ == "__main__":
    main()
