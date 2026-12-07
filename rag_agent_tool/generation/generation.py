"""Generación determinista con fuentes citadas y caché de respuestas (FEAT005).

Expone la clase ``Generator`` (singleton) cuya interfaz canónica es::

    Generator.answer(question, chunks=None, temperature=0.0, ...) \
        -> {answer, sources, context_chunks, model, cached, question}

Cuando ``chunks`` se omite se recupera con ``retrieve()``. Las respuestas se
cachan en la tabla ``cache`` con clave ``gen:<sha256>`` para evitar volver a
llamar al LLM en preguntas repetidas.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from config.settings import get_settings
from db.models import CacheEntry
from db.session import init_db, session_scope
from rag_agent_tool.generation.prompt import build_messages
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.utils.llm import chat_completion

logger = get_logger(__name__)
_CITATION = re.compile(r"\[(\d+)\]")
_NO_EVIDENCE = "No encontré información suficiente en las fuentes para responder."


def _gen_cache_key(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    temperature: float,
    model: str,
    max_tokens: int,
) -> str:
    """Clave que incluye todo lo que altera la respuesta del LLM."""
    payload = f"{question}|{temperature}|{model}|{max_tokens}|" + "|".join(
        c.get("content", "") for c in chunks
    )
    return "gen:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Generator:
    """Singleton de generación determinista con caché de respuestas."""

    _instance: "Generator | None" = None

    def __new__(cls) -> "Generator":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── caché ──────────────────────────────────────────────────────────

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        settings = get_settings()
        if not settings.cache_enabled:
            return None
        init_db()
        with session_scope() as session:
            row = session.execute(
                select(CacheEntry).where(CacheEntry.key == key)
            ).scalar_one_or_none()
        if row is None:
            return None
        from datetime import datetime, timezone

        if row.expires_at and row.expires_at < datetime.now(timezone.utc):
            init_db()
            with session_scope() as session:
                session.execute(delete(CacheEntry).where(CacheEntry.key == key))
            return None
        return row.value

    def _cache_set(self, key: str, value: dict[str, Any]) -> None:
        settings = get_settings()
        if not settings.cache_enabled:
            return
        from datetime import datetime, timedelta, timezone

        expires_at = datetime.now(timezone.utc) + timedelta(
            seconds=settings.cache_ttl_seconds
        )
        init_db()
        with session_scope() as session:
            stmt = (
                insert(CacheEntry)
                .values(key=key, value=value, hits=0, expires_at=expires_at)
                .on_conflict_do_update(
                    constraint="cache_pkey",
                    set_=dict(value=value, expires_at=expires_at),
                )
            )
            session.execute(stmt)

    # ── API pública ────────────────────────────────────────────────────

    def answer(
        self,
        question: str,
        *,
        chunks: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        source: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Responde ``question`` basándose en ``chunks`` (o recuperándolos).

        ``temperature=None`` usa ``RAG_LLM_TEMPERATURE``; el valor efectivo se
        propaga al LLM y forma parte de la clave de caché.

        Returns:
            dict con `question`, `answer`, `sources`, `context_chunks`,
            `model`, `cached` y `temperature`.
        """
        settings = get_settings()
        if temperature is None:
            temperature = settings.llm_temperature
        if chunks is None:
            chunks = retrieve(question, top_k=top_k, source=source)

        if not chunks:
            return {
                "question": question,
                "answer": _NO_EVIDENCE,
                "sources": [],
                "context_chunks": [],
                "model": settings.llm_model,
                "cached": False,
                "temperature": temperature,
            }

        cache_key = _gen_cache_key(
            question,
            chunks,
            temperature=temperature,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
        )
        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                cached = dict(cached)
                cached["cached"] = True
                return cached

        text = chat_completion(
            build_messages(question, chunks), temperature=temperature
        )
        used_indices = sorted({int(n) for n in _CITATION.findall(text)})
        used_indices = [i for i in used_indices if 1 <= i <= len(chunks)]
        sources = [
            {
                "index": i,
                "source": chunks[i - 1]["source"],
                "score": chunks[i - 1]["score"],
                "chunk_id": chunks[i - 1]["id"],
            }
            for i in used_indices
        ]
        result = {
            "question": question,
            "answer": text,
            "sources": sources,
            "context_chunks": chunks,
            "model": settings.llm_model,
            "cached": False,
            "temperature": temperature,
            "metadata": {
                "model": settings.llm_model,
                "temperature": temperature,
            },
        }

        if use_cache:
            self._cache_set(cache_key, result)

        return result
