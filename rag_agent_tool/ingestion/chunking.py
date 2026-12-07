"""Chunking con solapamiento y cortes por párrafo/frase."""

from __future__ import annotations

import re


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_units(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= 1200:
            units.append(paragraph)
            continue
        units.extend(s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip())
    return units or ([text.strip()] if text.strip() else [])


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    units = _split_units(text)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
        else:
            current = unit
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].strip())
            start = max(chunk_size - chunk_overlap, 1)
            current = current[start:].strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if c]
