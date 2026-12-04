"""API REST: contrato de tools, ingesta/scraping y ejecución sobre el mismo código MCP."""

from __future__ import annotations

from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_agent_tool import __version__
from rag_agent_tool.agent import tools
from rag_agent_tool.ingestion.ingest import ingest
from rag_agent_tool.ingestion.scrape import scrape
from rag_agent_tool.server import create_server

app = FastAPI(title="MCP RAG Tool", version=__version__)

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: getattr(tools, name) for name in tools.TOOL_NAMES
}


class InvokeRequest(BaseModel):
    arguments: dict[str, Any] = {}


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1)


class ScrapeRequest(BaseModel):
    url: str = Field(..., min_length=1)
    max_depth: int | None = Field(default=None, ge=0)
    max_pages: int | None = Field(default=None, ge=0)
    save: bool = False
    ingest: bool = False


def _run(fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    try:
        return fn(**kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (IsADirectoryError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/tools")
async def list_tools() -> list[dict[str, Any]]:
    registered = await create_server().list_tools()
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
        }
        for tool in registered
    ]


@app.get("/status")
async def status() -> dict[str, Any]:
    return tools.rag_status()


@app.post("/ingest")
def ingest_source(request: IngestRequest) -> dict[str, Any]:
    return _run(ingest, source=request.source)


@app.post("/scrape")
def scrape_url(request: ScrapeRequest) -> dict[str, Any]:
    return _run(
        scrape,
        url=request.url,
        max_depth=request.max_depth,
        max_pages=request.max_pages,
        save=request.save,
        ingest=request.ingest,
    )


@app.post("/tools/{name}/invoke")
async def invoke(name: str, request: InvokeRequest) -> dict[str, Any]:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        raise HTTPException(status_code=404, detail=f"Unknown tool: {name}")
    try:
        return fn(**request.arguments)
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
