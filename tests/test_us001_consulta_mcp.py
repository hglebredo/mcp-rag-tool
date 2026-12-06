"""US001: consulta al RAG desde un cliente MCP (stdio)."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from api.app import app
from rag_agent_tool.server import create_server


class _FakeGenerator:
    """Sustituye a ``Generator`` por su interfaz pública (``answer``)."""

    def __init__(self):
        pass

    def answer(self, question, **kwargs):
        return {
            "question": question,
            "answer": "El servidor expone siete herramientas [1].",
            "sources": [
                {"index": 1, "source": "manual.pdf", "score": 0.93, "chunk_id": 1}
            ],
            "context_chunks": [],
            "model": "gpt-4o-mini",
            "cached": False,
            "temperature": 0.0,
        }


def test_us001_retrieve_then_answer(fake_retrieve, monkeypatch):
    monkeypatch.setattr("rag_agent_tool.agent.tools.Generator", _FakeGenerator)

    async def _check():
        server = create_server()
        retrieved = await server.call_tool("rag_retrieve", {"query": "herramientas"})
        answered = await server.call_tool("rag_answer", {"question": "¿cuántas tools?"})
        return retrieved.structured_content, answered.structured_content

    retrieved, answered = asyncio.run(_check())
    assert len(retrieved["chunks"]) == 2
    assert "[1]" in answered["answer"]
    assert answered["sources"][0]["source"] == "manual.pdf"


def test_rest_tools_contract_matches_mcp():
    async def _mcp_tools():
        registered = await create_server().list_tools()
        return {
            t.name: {"description": t.description, "input_schema": t.input_schema}
            for t in registered
        }

    mcp_tools = asyncio.run(_mcp_tools())
    with TestClient(app) as client:
        tools = client.get("/tools").json()
    rest_tools = {
        t["name"]: {"description": t["description"], "input_schema": t["input_schema"]}
        for t in tools
    }
    assert rest_tools == mcp_tools


def test_status_lists_all_tools():
    with TestClient(app) as client:
        status = client.get("/status").json()
    assert len(status["tools"]) == 7
    assert status["version"] == "1.0.0"
