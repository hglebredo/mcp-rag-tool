"""Generate an observability report from the MCP RAG Tool.

Aggregates data from /metrics, /logs, and /status endpoints
to provide a comprehensive system health snapshot for agents.

Usage (CLI):
    python -m agents.observability_report

Or import:
    from agents.observability_report generate_report
"""

import requests

from ._auth import authorized_headers


def fetch_metrics() -> str | None:
    """Call GET /metrics and return the metrics text."""
    base_url = "http://localhost:8000"
    try:
        resp = requests.get(f"{base_url}/metrics", headers=authorized_headers())
        resp.raise_for_status()
    except requests.RequestException:
        return None
    else:
        return resp.text


def fetch_logs(lines: int = 50) -> list[dict] | None:
    """Call GET /logs and return parsed log entries."""
    base_url = "http://localhost:8000"
    try:
        resp = requests.get(
            f"{base_url}/logs", headers=authorized_headers(), params={"lines": lines}
        )
        resp.raise_for_status()
    except requests.RequestException:
        return None
    else:
        return resp.json().get("lines", [])


def fetch_status() -> dict | None:
    """Call GET /status and return the status dict."""
    base_url = "http://localhost:8000"
    try:
        resp = requests.get(f"{base_url}/status", headers=authorized_headers())
        resp.raise_for_status()
    except requests.RequestException:
        return None
    else:
        return resp.json()


def generate_report(metrics_lines: int = 200, log_lines: int = 50) -> str:
    """Generate a human-readable observability report."""
    parts = []

    parts.append("=" * 60)
    parts.append("📊 MCP RAG TOOL - Observability Report")
    parts.append("=" * 60)
    parts.append("")

    # System status
    parts.append("1. SYSTEM STATUS")
    parts.append("-" * 40)
    status = fetch_status()
    if status:
        parts.append(f"   Status general: {status.get('status', 'desconocido')}")
        parts.append(f"   Versión: {status.get('version', 'desconocido')}")
        parts.append(f"   Transport: {status.get('transport', 'desconocido')}")
        tools = status.get("tools", [])
        parts.append(f"   Tools registradas: {len(tools)}")
        cfg = status.get("config", {})
        if cfg:
            for k in ("llm_model", "embedding_model", "cache_enabled", "agentic_enabled"):
                if k in cfg:
                    parts.append(f"   - {k}: {cfg[k]}")
        db = status.get("database", {})
        if db:
            db_conn = db.get("connected", False)
            parts.append(f"   Base de datos: {'✅ Conectada' if db_conn else '❌ No conectada'}")
    else:
        parts.append("   ❌ No se pudo obtener el status")
    parts.append("")

    # Metrics summary
    parts.append("2. MÉTRICAS RESUMIDAS")
    parts.append("-" * 40)
    metrics_text = fetch_metrics()
    if metrics_text:
        # Parse key metrics from the Prometheus text format
        lines = metrics_text.split("\n")
        counted = 0
        for line in lines:
            if counted >= metrics_lines:
                break
            # Look for common metric patterns
            if line and not line.startswith("#") and not line.startswith("_"):
                # Simple counter/histogram summary
                if any(prefix in line for prefix in ("_total", "_sum", "_bucket")):
                    parts.append(f"   {line.strip()}")
                    counted += 1
        if counted == 0:
            parts.append("   (métricas disponibles pero sin patrones reconocidos)")
    else:
        parts.append("   ❌ No se pudieron obtener métricas")
    parts.append("")

    # Recent logs
    parts.append(f"3. ÚLTIMOS {log_lines} REGISTROS DE LOG")
    parts.append("-" * 40)
    logs = fetch_logs(log_lines)
    if logs:
        for entry in logs[:log_lines]:
            ts = entry.get("ts", "")
            level = entry.get("level", "INFO")
            logger = entry.get("logger", "desconocido")
            msg = entry.get("msg", "")
            parts.append(f"   [{ts}] {level} {logger}: {msg}")
    else:
        parts.append("   ❌ No se pudieron obtener registros de log")
    parts.append("")

    # Summary
    parts.append("4. RESUMEN EJECUTIVO")
    parts.append("-" * 40)
    if status:
        s = status.get("status", "desconocido")
        parts.append(f"   Estado general: {s}")
        if "database" in status and "connected" in status.get("database", {}):
            parts.append(f"   BD conectada: {status['database']['connected']}")
    parts.append("   • Use 'python -m agents.check_status' para reporte detallado")
    parts.append("   • Use 'python -m agents.query_answer \"pregunta\"' para pruebas")
    parts.append("")

    parts.append("=" * 60)
    return "\n".join(parts)


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Genera un informe de observabilidad del MCP RAG Tool"
    )
    parser.add_argument(
        "--metrics-lines",
        type=int,
        default=200,
        help="Número de líneas de métricas a incluir (default: 200)",
    )
    parser.add_argument(
        "--log-lines", type=int, default=50, help="Número de líneas de log a incluir (default: 50)"
    )
    args = parser.parse_args()

    report = generate_report(metrics_lines=args.metrics_lines, log_lines=args.log_lines)
    print(report)


if __name__ == "__main__":
    main()
