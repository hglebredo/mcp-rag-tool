"""Normalización del texto extraído antes de trocearlo e indexarlo."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACES = re.compile(
    r"[ \t\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+"
)
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def preprocess_text(text: str) -> str:
    """Limpia controles, unifica saltos de línea y colapsa espacios sin perder
    párrafos."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS.sub("", normalized)
    normalized = _HORIZONTAL_SPACES.sub(" ", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    normalized = _EXTRA_BLANK_LINES.sub("\n\n", "\n".join(lines))
    return normalized.strip()
