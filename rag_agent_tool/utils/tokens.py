"""Conteo y truncamiento de tokens para control del contexto del LLM.

Intenta usar ``tiktoken`` (codificación ``cl100k_base``, aproximación para
modelos OpenAI-compatibles). Si no está instalado, usa una estimación
conservadora por caracteres (~3 caracteres por token, adecuado para español).
"""

from __future__ import annotations

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))

except ImportError:  # pragma: no cover - fallback si no hay tiktoken

    def count_tokens(text: str) -> int:
        # Estimación conservadora: en español/multilingüe un token rinde ~3 chars
        return max(1, len(text) // 3)


__all__ = ["count_tokens"]
