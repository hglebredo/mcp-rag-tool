"""Servidor MCP con 7 tools RAG + 3 GraphRAG y contrato compartido con la API REST."""

from __future__ import annotations

import asyncio

from rag_agent_tool.server import create_server

EXPECTED_TOOLS = {
    "rag_retrieve",
    "rag_rerank",
    "rag_answer",
    "rag_converse",
    "rag_reingest",
    "rag_scrape",
    "rag_status",
    # GraphRAG tools
    "graph_retrieve",
    "graph_answer",
    "graph_converse",
}


def test_server_registers_seven_tools_with_typed_schemas():
    async def _check():
        server = create_server()
        registered = await server.list_tools()
        names = {tool.name for tool in registered}
        assert names == EXPECTED_TOOLS

        expected_params = {
            "rag_retrieve": ({"query", "top_k", "source"}, ["query"]),
            "rag_rerank": ({"query", "top_k", "source"}, ["query"]),
            "rag_answer": (
                {"question", "top_k", "source", "session_id"},
                ["question"],
            ),
            "rag_converse": (
                {"question", "top_k", "source", "history", "session_id"},
                ["question"],
            ),
            "rag_reingest": ({"source"}, []),
            "rag_scrape": ({"url", "max_depth", "max_pages", "save", "ingest"}, ["url"]),
            "rag_status": (set(), []),
            # GraphRAG params
            "graph_retrieve": ({"query", "top_k", "method"}, ["query"]),
            "graph_answer": ({"question", "top_k", "method"}, ["question"]),
            "graph_converse": ({"question", "top_k", "method", "history"}, ["question"]),
        }
        for tool in registered:
            params, required = expected_params[tool.name]
            assert set(tool.input_schema["properties"]) == params
            assert tool.input_schema.get("required", []) == required
            assert tool.description

    asyncio.run(_check())


def test_mcp_call_rag_retrieve_returns_chunks(fake_retrieve):
    async def _check():
        server = create_server()
        result = await server.call_tool("rag_retrieve", {"query": "herramientas MCP"})
        assert result.is_error is False
        payload = result.structured_content
        assert payload["query"] == "herramientas MCP"
        assert len(payload["chunks"]) == 2
        assert payload["chunks"][0]["source"] == "manual.pdf"

    asyncio.run(_check())
