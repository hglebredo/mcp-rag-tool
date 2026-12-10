"""List available MCP tools via REST API.

Usage (CLI):
    python -m agents.list_tools

Or import:
    from agents.list_tools import list_tools
"""

import sys
import requests
from ._auth import authorized_headers, get_api_key


def list_tools() -> dict:
    """Call GET /tools and return the list of registered tools."""
    from api.app import app
    # We need the base URL - use a default or detect
    # For simplicity, use localhost:8000
    base_url = "http://localhost:8000"
    resp = requests.get(f"{base_url}/tools", headers=authorized_headers())
    resp.raise_for_status()
    return resp.json()


def main():
    """CLI entry point."""
    try:
        tools = list_tools()
        print(f"📦 Available tools ({len(tools)}):\n")
        for tool in tools:
            name = tool.get("name", "unknown")
            desc = tool.get("description", "")
            print(f"  - {name}")
            if desc:
                print(f"    {desc}")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Asegúrate de que el servidor MCP esté corriendo en http://localhost:8000")
        print("   y de que RAG_API_KEY esté configurado si es necesario.")
        sys.exit(1)


if __name__ == "__main__":
    main()