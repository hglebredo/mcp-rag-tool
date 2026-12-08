"""Contexto de correlación por request (request-id) con contextvars.

También centraliza el formato de los registros de observabilidad: los
``JsonFormatter``/``TextFormatter`` de ``logging.py`` y ``async_logging.py``
delegan en :func:`format_record` para que emitan el mismo conjunto de campos
(JSON por línea / extras ``key=value``) sin duplicar la lógica.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from uuid import uuid4

_request_id: ContextVar[str] = ContextVar("rag_request_id", default="")

# Atributos estándar de LogRecord: todo lo demás en record.__dict__ es "extra".
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName", "request_id"}


def _iter_extras(record: logging.LogRecord) -> list[tuple[str, object]]:
    return [
        (key, value)
        for key, value in record.__dict__.items()
        if key not in _STANDARD_ATTRS and not key.startswith("_")
    ]


class ContextFilter(logging.Filter):
    """Inyecta los campos de contexto (request-id) en cada registro.

    Se usa en el path síncrono de ``logging.py``. El path asíncrono inyecta
    los mismos campos con :class:`ContextInjectorFilter`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"  # type: ignore[attr-defined]
        return True


class JsonFormatter(logging.Formatter):
    """Un evento JSON por línea: ts, level, logger, msg, request_id + extras."""

    def format(self, record: logging.LogRecord) -> str:
        return format_record(record)


class TextFormatter(logging.Formatter):
    """Formato legible para desarrollo: añade los extras como ``key=value``."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = " ".join(
            f"{key}={value}"
            for key, value in _iter_extras(record)
        )
        return f"{base} | {extras}" if extras else base


def _format_exc(record: logging.LogRecord) -> str:
    formatter = logging.Formatter()
    return formatter.formatException(record.exc_info)


def format_record(record: logging.LogRecord) -> str:
    """Formatea un registro en una línea JSON (formato por defecto del proyecto).

    Campos fijos: ``ts``, ``level``, ``logger``, ``msg``, ``request_id``.
    Los extras (operation/component/user/ip entre otros) se añaden como
    campos del JSON.
    """
    extras = dict(_iter_extras(record))
    payload: dict[str, object] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": record.levelname,
        "logger": record.name,
        "msg": record.getMessage(),
        "request_id": getattr(record, "request_id", None) or get_request_id() or "-",
    }
    payload.update(extras)
    if record.exc_info:
        payload["exc"] = _format_exc(record.exc_info)
    return json.dumps(payload, ensure_ascii=False, default=str)


def new_request_id() -> str:
    """Genera un identificador nuevo (hex de 32 caracteres)."""

    return uuid4().hex


def set_request_id(value: str) -> Token:
    """Fija el request-id en el contexto actual y devuelve el token para resetearlo."""

    return _request_id.set(value)


def reset_request_id(token: Token) -> None:
    """Restaura el contexto al estado anterior a :func:`set_request_id`."""

    _request_id.reset(token)


def get_request_id() -> str:
    """Devuelve el request-id del contexto actual o cadena vacía si no hay."""

    return _request_id.get()


__all__ = [
    "ContextFilter",
    "format_record",
    "get_request_id",
    "new_request_id",
    "reset_request_id",
    "set_request_id",
]