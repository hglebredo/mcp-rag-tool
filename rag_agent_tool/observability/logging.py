"""Logging estructurado (JSON por defecto) con request-id correlacionado.

``setup_logging`` configura el logger raíz una sola vez por proceso; todos los
eventos del proyecto se emiten con ``extra={"event": ..., ...}`` y el
formateador incluye ``request_id`` del contexto (ver ``context.py``).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from config.settings import get_settings
from rag_agent_tool.observability.async_logging import setup_async_logging
from rag_agent_tool.observability.context import get_request_id

# Atributos estándar de LogRecord: todo lo demás en record.__dict__ es "extra".
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName", "request_id"}


class ContextFilter(logging.Filter):
    """Inyecta el request-id del contexto en cada registro."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"  # type: ignore[attr-defined]
        return True


class JsonFormatter(logging.Formatter):
    """Un evento JSON por línea: ts, level, logger, msg, request_id + extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id() or "-",
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """Formato legible para desarrollo: añade los extras como ``key=value``."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = " ".join(
            f"{key}={value}"
            for key, value in record.__dict__.items()
            if key not in _STANDARD_ATTRS and not key.startswith("_")
        )
        return f"{base} | {extras}" if extras else base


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