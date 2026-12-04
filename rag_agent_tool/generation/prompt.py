"""Prompts deterministas y anti-alucinación."""

from __future__ import annotations

from typing import Any

from rag_agent_tool.retrieval.retrieve import retrieve

SYSTEM_PROMPT = """Eres un asistente RAG. Responde SOLO usando el CONTEXTO numerado.
- No inventes datos, fechas ni citas.
- Cita cada afirmación con el formato [n], donde n es el número del fragmento usado.
- Si el contexto no contiene la respuesta, responde exactamente:
  "No encontré información suficiente en las fuentes para responder."
- Sé conciso y directo."""


def build_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "fuente-desconocida")
        blocks.append(f"[{i}] Fuente: {source}\n{chunk.get('content', '')}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"CONTEXTO:\n{build_context(chunks)}\n\nPREGUNTA: {question}",
        },
    ]
