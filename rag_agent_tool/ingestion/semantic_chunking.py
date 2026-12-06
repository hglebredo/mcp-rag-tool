"""Chunking semántico opcional: corta donde baja la similitud entre frases.

Sin un embedder explícito delega en el chunking determinista de `chunking.py`,
de modo que la ingesta base nunca depende de una llamada extra al LLM.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from rag_agent_tool.ingestion.chunking import chunk_text

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
EmbedFn = Callable[[list[str]], list[list[float]]]


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _apply_overlap(
    chunks: list[str], *, chunk_size: int, chunk_overlap: int
) -> list[str]:
    if chunk_overlap <= 0:
        return chunks
    result: list[str] = []
    previous = ""
    for chunk in chunks:
        available = max(chunk_size - len(chunk) - 2, 0)
        tail_len = min(chunk_overlap, available)
        tail = previous[-tail_len:] if previous and tail_len else ""
        result.append(f"{tail}\n\n{chunk}".strip() if tail else chunk)
        previous = chunk
    return result


def semantic_chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    embed: EmbedFn | None = None,
) -> list[str]:
    """Agrupa frases contiguas y corta en las fronteras menos similares.

    `embed` recibe la lista de frases y devuelve sus vectores. El umbral de corte
    es la mediana de similitudes adyacentes, así se adapta a cada documento.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
    if embed is None:
        return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    sentences = _split_sentences(text)
    if len(sentences) < 2:
        return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    vectors = embed(sentences)
    if len(vectors) != len(sentences):
        raise ValueError("embed debe devolver un vector por frase")

    similarities = [
        _cosine(vectors[i - 1], vectors[i]) for i in range(1, len(sentences))
    ]
    threshold = sorted(similarities)[len(similarities) // 2]

    groups: list[str] = []
    current: list[str] = []
    current_len = 0
    for index, sentence in enumerate(sentences):
        candidate_len = current_len + len(sentence) + (1 if current else 0)
        boundary = index > 0 and similarities[index - 1] < threshold
        if current and (
            candidate_len > chunk_size or (boundary and current_len >= chunk_size // 2)
        ):
            groups.append(" ".join(current))
            current = []
            current_len = 0
            candidate_len = len(sentence)
        current.append(sentence)
        current_len = candidate_len
    if current:
        groups.append(" ".join(current))

    split_groups: list[str] = []
    for group in groups:
        if len(group) <= chunk_size:
            split_groups.append(group)
        else:
            split_groups.extend(
                chunk_text(group, chunk_size=chunk_size, chunk_overlap=0)
            )
    return _apply_overlap(
        split_groups, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
