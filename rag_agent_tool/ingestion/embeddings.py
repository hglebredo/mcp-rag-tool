"""Embeddings de chunks: validación de entrada y lotes configurables."""

from __future__ import annotations

from rag_agent_tool.utils.llm import embed_texts

__all__ = ["embed_chunks", "embed_texts"]


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Genera un embedding por chunk, rechazando entradas vacías."""
    if any(not chunk.strip() for chunk in chunks):
        raise ValueError("No se pueden generar embeddings de chunks vacíos")
    return embed_texts(chunks)
