"""Servidor MCP (stdio) que expone las 7 tools RAG."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from config.settings import get_settings
from rag_agent_tool import __version__
from rag_agent_tool.agent.tools import (
    graph_answer,
    graph_converse,
    graph_retrieve,
    rag_answer,
    rag_converse,
    rag_reingest,
    rag_rerank,
    rag_retrieve,
    rag_scrape,
    rag_status,
)
from rag_agent_tool.observability.logging import setup_logging


def create_server() -> MCPServer:
    server = MCPServer(
        "mcp-rag-tool",
        version=__version__,
        instructions=(
            "Servidor RAG con tools para recuperar, rerankear, responder, "
            "conversar, reindexar, scrapear y consultar estado."
        ),
    )

    server.tool()(rag_retrieve)
    server.tool()(rag_rerank)
    server.tool()(rag_answer)
    server.tool()(rag_converse)
    server.tool()(rag_reingest)
    server.tool()(rag_scrape)
    server.tool()(rag_status)
    # GraphRAG tools
    server.tool()(graph_retrieve)
    server.tool()(graph_answer)
    server.tool()(graph_converse)
    return server


# Instancia idiomática de FastMCP/MCPServer para `mcp dev` y clientes que importan el módulo.
mcp = create_server()


def main() -> None:
    settings = get_settings()
    setup_logging()
    mcp.run(transport=settings.mcp_transport)


if __name__ == "__main__":
    main()
