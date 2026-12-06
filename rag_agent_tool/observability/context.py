"""Contexto de correlación por request (request-id) con contextvars."""

from __future__ import annotations

from contextvars import ContextVar, Token
from uuid import uuid4

_request_id: ContextVar[str] = ContextVar("rag_request_id", default="")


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
