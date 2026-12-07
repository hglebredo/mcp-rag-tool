"""Logging asíncrono basado en QueueHandler + QueueListener.

Permite emitir registros desde hilos críticos —incluido el event loop de
asyncio de FastAPI— sin bloquear: ``QueueHandler`` escribe en una cola en
memoria (operación rápida) y un ``QueueListener`` ejecuta en un hilo dedicado
los handlers reales (archivo rotado, stderr, red, etc.).

Inspirado en el Logging Cookbook de Python:
- "Dealing with handlers that block" → QueueHandler / QueueListener.
- "Use of contextvars" → contexto correlacionado por request.
- "Multiple handlers and formatters" → consola + archivo con niveles distintos.

Uso rápido::

    from rag_agent_tool.observability.async_logging import setup_async_logging

    setup_async_logging(
        level=logging.INFO,
        log_file="logs/rag.log",
        json_format=True,
    )

    logger = get_logger("rag.ingestion")
    logger.info("Ingesta iniciada", extra={"source": "manual.pdf"})
"""

from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
from contextvars import ContextVar
from datetime import datetime, timezone
from logging.handlers import QueueHandler, QueueListener
from typing import Any

from rag_agent_tool.observability.context import get_request_id

# ---------------------------------------------------------------------------
# Context vars para enriquecimiento de registros (correlación por request)
# request_id se reutiliza del módulo context.py para mantener un único contexto.
# ---------------------------------------------------------------------------

_operation: ContextVar[str] = ContextVar("rag_operation", default="-")
_component: ContextVar[str] = ContextVar("rag_component", default="-")
_user: ContextVar[str] = ContextVar("rag_user", default="-")
_ip: ContextVar[str] = ContextVar("rag_ip", default="-")


def set_operation(value: str):
    return _operation.set(value)


def reset_operation(token):
    _operation.reset(token)


def set_component(value: str):
    return _component.set(value)


def reset_component(token):
    _component.reset(token)


def set_user(value: str):
    return _user.set(value)


def reset_user(token):
    _user.reset(token)


def set_ip(value: str):
    return _ip.set(value)


def reset_ip(token):
    _ip.reset(token)


# Atributos estándar de LogRecord: todo lo demás en record.__dict__ es "extra".
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName"}


class ContextInjectorFilter(logging.Filter):
    """Inyecta campos contextuales en cada LogRecord mediante contextvars."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        record.operation = _operation.get()
        record.component = _component.get()
        record.user = _user.get()
        record.ip = _ip.get()
        return True


class JsonFormatter(logging.Formatter):
    """Un evento JSON por línea con los campos contextuales enriquecidos."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
            "operation": getattr(record, "operation", "-"),
            "component": getattr(record, "component", "-"),
            "user": getattr(record, "user", "-"),
            "ip": getattr(record, "ip", "-"),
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


class AsyncLogManager:
    """Gestiona el ciclo de vida del QueueListener y el QueueHandler raíz."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(-1)  # sin límite de tamaño
        self._queue_handler: QueueHandler | None = None
        self._listener: QueueListener | None = None
        self._root = logging.getLogger()
        self._started = False
        self._lock = threading.Lock()

    def start(
        self,
        level: int = logging.INFO,
        *,
        log_file: str | None = None,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
        json_format: bool = True,
        console_stream = sys.stderr,
    ) -> None:
        """Arranca el listener asíncrono y adjunta el QueueHandler al root logger.

        Parámetros
        ----------
        level:
            Nivel mínimo para el handler de consola.
        log_file:
            Si se indica, se añade un ``RotatingFileHandler`` con rotación.
        max_bytes / backup_count:
            Tamaño máximo y copias de seguridad del archivo rotado.
        json_format:
            ``True`` → JSON por línea; ``False`` → texto legible.
        console_stream:
            Destino de consola (por defecto ``sys.stderr`` para no contaminar
            el canal stdio de MCP).
        """
        with self._lock:
            if self._started:
                return
            self._started = True

            formatter: logging.Formatter = (
                JsonFormatter() if json_format else TextFormatter(
                    "%(asctime)s %(levelname)-7s [%(name)s] "
                    "rid=%(request_id)s op=%(operation)s "
                    "cmp=%(component)s usr=%(user)s ip=%(ip)s %(message)s"
                )
            )

            handlers: list[logging.Handler] = []

            # Consola: solo lo que pide el usuario (nivel `level` en adelante).
            ch = logging.StreamHandler(console_stream)
            ch.setLevel(level)
            ch.setFormatter(formatter)
            ch.addFilter(ContextInjectorFilter())
            handlers.append(ch)

            # Archivo rotado: siempre DEBUG en adelante, conserva historial.
            if log_file:
                directory = os.path.dirname(os.path.abspath(log_file))
                if directory:
                    os.makedirs(directory, exist_ok=True)
                fh = logging.handlers.RotatingFileHandler(
                    log_file,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding="utf-8",
                )
                fh.setLevel(logging.DEBUG)
                fh.setFormatter(formatter)
                fh.addFilter(ContextInjectorFilter())
                handlers.append(fh)

            # QueueListener procesa la cola en segundo plano (no bloquea).
            self._listener = QueueListener(
                self._queue,
                *handlers,
                respect_handler_level=True,
            )
            self._listener.start()

            # QueueHandler en root: escritura rápida, sin formato pesado.
            self._queue_handler = QueueHandler(self._queue)
            self._queue_handler.setLevel(logging.DEBUG)
            self._queue_handler.addFilter(ContextInjectorFilter())
            self._root.addHandler(self._queue_handler)
            self._root.setLevel(logging.DEBUG)

            # Silenciar access log de uvicorn (redundante con el middleware).
            logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

            atexit.register(self.stop)

    def stop(self) -> None:
        """Detiene el listener y limpia handlers. Idempotente."""
        with self._lock:
            if not self._started:
                return
            self._started = False
            if self._queue_handler is not None:
                self._root.removeHandler(self._queue_handler)
                self._queue_handler = None
            if self._listener is not None:
                self._listener.stop()
                self._listener = None


# Instancia singleton del gestor asíncrono.
_manager = AsyncLogManager()


def setup_async_logging(
    level: int = logging.INFO,
    *,
    log_file: str | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    json_format: bool = True,
    console_stream = sys.stderr,
) -> None:
    """Configura el logging asíncrono del proyecto.

    Ver :class:`AsyncLogManager.start` para descripción de parámetros.
    """
    _manager.start(
        level=level,
        log_file=log_file,
        max_bytes=max_bytes,
        backup_count=backup_count,
        json_format=json_format,
        console_stream=console_stream,
    )


def stop_async_logging() -> None:
    _manager.stop()


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger con el nombre dado (util por defecto en módulos)."""
    return logging.getLogger(name)


__all__ = [
    "AsyncLogManager",
    "ContextInjectorFilter",
    "JsonFormatter",
    "TextFormatter",
    "get_logger",
    "setup_async_logging",
    "stop_async_logging",
    "set_operation",
    "reset_operation",
    "set_component",
    "reset_component",
    "set_user",
    "reset_user",
    "set_ip",
    "reset_ip",
]
