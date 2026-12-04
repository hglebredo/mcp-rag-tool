"""Capa de acceso a PostgreSQL + pgvector."""

from db.session import init_db, session_scope

__all__ = ["init_db", "session_scope"]
