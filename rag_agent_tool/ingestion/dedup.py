"""Deduplicación determinista de chunks antes de generar embeddings."""

from __future__ import annotations

import re

_WHITESPACE = re.compile(r"\s+")


def fingerprint(text: str) -> str:
    """Clave de comparación insensible a mayúsculas y espacios."""
    return _WHITESPACE.sub(" ", text).strip().casefold()


def dedup_chunks(chunks: list[str]) -> list[str]:
    """Elimina chunks vacíos y repetidos conservando el orden de aparición."""
    seen: set[str] = set()
    unique: list[str] = []
    for chunk in chunks:
        key = fingerprint(chunk)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(chunk.strip())
    return unique
