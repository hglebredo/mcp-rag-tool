"""Generación determinista con fuentes citadas."""

from __future__ import annotations

import re
from typing import Any

from config.settings import get_settings
from rag_agent_tool.generation.prompt import build_messages
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.utils.llm import chat_completion

logger = get_logger(__name__)
_CITATION = re.compile(r"\[(\d+)\]")


def answer(
    question: str,
    *,
    top_k: int | None = None,
    source: str | None = None,
    chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    if chunks is None:
        chunks = retrieve(question, top_k=top_k, source=source)
    if not chunks:
        return {
            "question": question,
            "answer": "No encontré información suficiente en las fuentes para responder.",
            "sources": [],
            "metadata": {"model": settings.llm_model, "chunks": 0, "temperature": 0},
        }

    text = chat_completion(build_messages(question, chunks))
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
    return {
        "question": question,
        "answer": text,
        "sources": sources,
        "metadata": {
            "model": settings.llm_model,
            "chunks": len(chunks),
            "temperature": 0,
            "cited_chunks": used_indices,
        },
    }
