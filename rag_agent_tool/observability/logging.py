"""Logging estructurado (JSON por defecto) con request-id correlacionado.

``setup_logging`` configura el logger raíz una sola vez por proceso; todos los
eventos del proyecto se emiten con ``extra={"event": ..., ...}`` y el
formateador incluye ``request_id`` del contexto (ver ``context.py``).
"""

from __future__ import annotations

import logging
import sys

from config.settings import get_settings
from rag_agent_tool.observability.async_logging import setup_async_logging
from rag_agent_tool.observability.context import (
    ContextFilter,
    JsonFormatter,
    TextFormatter,
)


_initialized = False


def setup_logging(force: bool = False) -> None:
    """Configura el logger raíz según ``RAG_LOG_LEVEL`` y ``RAG_LOG_FORMAT``.

    Si ``RAG_LOG_ASYNC=true`` se usa el sistema asíncrono basado en
    ``QueueHandler`` + ``QueueListener`` (no bloquea el event loop ni los hilos
    de MCP); de lo contrario se usa el handler síncrono directo a stderr.

    Idempotente: solo reconfigura si ``force`` o la primera vez.
    """

    global _initialized
    if _initialized and not force:
        return

    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    if settings.log_async:
        setup_async_logging(
            level=level,
            log_file=settings.log_file,
            max_bytes=settings.log_max_bytes,
            backup_count=settings.log_backup_count,
            json_format=(settings.log_format.lower() == "json"),
        )
        _initialized = True
        return

    if settings.log_format.lower() == "json":
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = TextFormatter(
            "%(asctime)s %(levelname)-7s [%(name)s] rid=%(request_id)s %(message)s"
        )

    # stderr, no stdout: en el servidor MCP stdio, stdout es el canal JSON-RPC.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    handler.addFilter(ContextFilter())
    handler._rag_observability = True  # type: ignore[attr-defined]

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_rag_observability", False):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)

    # El access log propio de uvicorn es redundante con el middleware HTTP.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger con el nombre dado (util por defecto en módulos)."""

    return logging.getLogger(name)