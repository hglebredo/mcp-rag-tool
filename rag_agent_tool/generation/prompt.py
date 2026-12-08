"""Prompts deterministas y anti-alucinación con control de tokens."""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag_agent_tool.retrieval.retrieve import retrieve
from rag_agent_tool.utils.tokens import count_tokens

SYSTEM_PROMPT = """Eres un asistente RAG. Responde SOLO usando el CONTEXTO numerado.
- No inventes datos, fechas ni citas.
- Cita cada afirmación con el formato [n], donde n es el número del fragmento usado.
- Si el contexto no contiene la respuesta, responde exactamente:
  "No encontré información suficiente en las fuentes para responder."
- Sé extremadamente conciso y directo. Usa la menor cantidad de tokens posible:
  sin frases de relleno, sin introducciones, sin despedidas y sin repetir la pregunta."""


def _fit_chunks_to_tokens(
    chunks: list[dict[str, Any]],
    question: str,
    max_context_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Devuelve una copia de los chunks que caben en ``max_context_tokens``.

    Se asume que ``chunks`` viene ordenado por relevancia descendente (como
    devuelve ``retrieve``). Si el contexto completo excede el presupuesto, se
    eliminan chunks del final (menos relevantes) y, si aún así no cabe, se
    trunca el último chunk que entra.
    """
    if max_context_tokens is None:
        max_context_tokens = get_settings().max_context_tokens

    question_tokens = count_tokens(question)
    system_tokens = count_tokens(SYSTEM_PROMPT)
    overhead = 60  # etiquetas "CONTEXTO:", "PREGUNTA:", saltos de línea, etc.
    budget = max_context_tokens - question_tokens - system_tokens - overhead

    if budget <= 0:
        return []

    kept: list[dict[str, Any]] = []
    for chunk in chunks:
        source = chunk.get("source", "fuente-desconocida")
        content = chunk.get("content", "")
        block = f"[{len(kept) + 1}] Fuente: {source}\n{content}"
        block_tokens = count_tokens(block)

        if block_tokens <= budget:
            kept.append(dict(chunk))
            budget -= block_tokens
            continue

        # Intenta truncar el contenido para que quepa al menos un fragmento mínimo
        header_tokens = count_tokens(f"[{len(kept) + 1}] Fuente: {source}\n")
        remaining = budget - header_tokens
        if remaining > 30:
            chars = remaining * 3  # aproximación conservadora chars/token
            truncated = content[:chars].rsplit(" ", 1)[0]
            kept.append({**chunk, "content": truncated})
            budget = 0
        break

    return kept


def build_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "fuente-desconocida")
        blocks.append(f"[{i}] Fuente: {source}\n{chunk.get('content', '')}")
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    chunks: list[dict[str, Any]],
    max_context_tokens: int | None = None,
) -> list[dict[str, str]]:
    """Construye los mensajes del chat, truncando el contexto si excede tokens.

    No muta ``chunks``: el truncamiento se aplica internamente. Para obtener
    los chunks realmente usados (los que sobreviven al presupuesto de
    tokens, con los que se alinean las citas ``[n]``), use
    :func:`build_messages_with_context`.
    """
    messages, _ = build_messages_with_context(question, chunks, max_context_tokens)
    return messages


def build_messages_with_context(
    question: str,
    chunks: list[dict[str, Any]],
    max_context_tokens: int | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Construye los mensajes y devuelve también los chunks preparados.

    El truncamiento por tokens es heurístico (se recorta del final, menos
    relevantes primero). ``prepared`` son los chunks que caben en el
    presupuesto; los índices de citación ``[n]`` del prompt se alinean con
    ``prepared``, así que los consumidores deben usar ``prepared`` para
    mapear citas, no la lista original.
    """
    prepared = _fit_chunks_to_tokens(chunks, question, max_context_tokens)

    return (
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXTO:\n{build_context(prepared)}\n\nPREGUNTA: {question}",
            },
        ],
        prepared,
    )
