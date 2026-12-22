# MCP RAG Tool

[![CI](https://github.com/hglebredo/mcp-rag-tool/actions/workflows/ci.yml/badge.svg)](https://github.com/hglebredo/mcp-rag-tool/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![RAG](https://img.shields.io/badge/RAG-pgvector%20%2B%20Neo4j%20GraphRAG-green)
![MCP](https://img.shields.io/badge/MCP-10%20tools-orange)

**RAG-as-a-Service over any document corpus** — an MCP server + REST API that answers questions grounded in your documents (with citations, no hallucinations), backed by vector search and a knowledge graph, built for production: observability, resilience, evaluation and HITL included.

🇪🇸 [README en español](README.es.md)

```text
                        ┌─────────────────────────────────────────────┐
 Agents (MCP stdio) ──▶ │              MCP RAG Tool                   │ ◀── REST clients (HTTP)
                        │                                             │
                        │  10 tools: rag_* (vector RAG) + graph_*     │
                        │  agentic loop: retrieve → grade → rewrite   │
                        │  HITL approve / reject / edit               │
                        └──────┬──────────────┬──────────────┬────────┘
                               │              │              │
                    ┌──────────▼───┐   ┌──────▼──────┐  ┌────▼─────────┐
                    │  PostgreSQL  │   │    Neo4j    │  │ Observability│
                    │  + pgvector  │   │  GraphRAG   │  │ Prometheus,  │
                    │  chunks+cache│   │ Text2Cypher │  │ JSON logs,   │
                    └──────────▲───┘   └──────▲──────┘  │ LLM cost $   │
                               │              │         └──────────────┘
                    ┌──────────┴──────────────┴────────┐
                    │ Ingestion: PDF/DOCX/MD/CSV/XLSX/ │
                    │ HTML/URLs → chunking, dedup,     │
                    │ embeddings, idempotent re-ingest │
                    └──────────────────────────────────┘
```

## Overview

The `mcp-rag-tool` is an MCP (Model Context Protocol) server with integrated REST API implementing a complete RAG pipeline over _PostgreSQL/pgvector_ and a knowledge graph in _Neo4j_.

The system exposes ten tools: the seven vector RAG (`rag_retrieve`, `rag_rerank`, `rag_answer`, `rag_converse`, `rag_reingest`, `rag_scrape` and `rag_status`) and three GraphRAG over Neo4j (`graph_retrieve`, `graph_answer`, `graph_converse`). Vector RAG retrieves semantic fragments by vector similarity in pgvector; GraphRAG queries the knowledge graph with typed entity relationships, combining VectorRetriever (similarity over graph nodes) and Text2Cypher (translation of questions to Cypher). The ingestion pipeline covers loading, preprocessing, deduplication, chunking with overlap, embedding generation and persistence; the optional agentic loop implements a _retrieve → grade → rewrite cycle with configurable limit_ and support for _human-in-the-loop (HITL)_.

## Quickstart

```bash
cp .env.example .env      # set OPENAI-compatible LLM + embeddings keys
docker compose up --build # pgvector + neo4j + rag-api (port 8000)
curl -X POST http://localhost:8000/answer -H "Content-Type: application/json" \
  -d '{"question": "What does the documentation say about X?"}'
```

## Capabilities currently available

**Code:** `rag_agent_tool/server.py::create_server`, `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/agent/agentic.py::rag_answer_agentic`, `rag_agent_tool/ingestion/ingest.py::ingest`.

- MCP Server via Python SDK (`MCPServer`, old `FastMCP`) in `rag_agent_tool/server.py`.
- Single tool contract, with typed signatures, docstrings and `@track_tool`.
- Semantic retrieval with pgvector, deterministic response with citations and basic agentic mode.
- Multi-format ingestion: PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML and URLs.
- Preprocessing, deduplication, chunking with overlap (and optional semantic chunking).
- BFS scraping with depth/page limits, saving and indexing.
- Idempotent ingestion: replaces chunks and cleans the cache.
- REST API with `POST /ingest`, `POST /scrape`, `GET /tools`, `GET /status`,
  `GET /health`, `GET /metrics`, `GET /sources`, `GET /cache/stats`,
  `GET /sessions`, `DELETE /cache` (purge), `POST /evaluate`, `POST /retrieve`, `POST /answer`,
  `POST /answer/resume` and `POST /tools/{name}/invoke`.
- Retries with backoff on transient errors (429/5xx/timeouts) in
  LLM and embedding calls, with configuration
  `RAG_LLM_MAX_RETRIES`, `RAG_LLM_TIMEOUT_SECONDS` and
  `RAG_EMBEDDING_TIMEOUT_SECONDS`.
- Contract tests, MCP, ingestion, evaluation, observability, resilience
  and the use cases.
- Docker deployment: `Dockerfile` (`python:3.12-slim`) and `docker-compose.yml` with `pgvector` (5432), `neo4j` (7687/7474) and `rag-api` (port 8000); the `rag-api` service runs the REST API and MCP code from the single image using `env_file: .env`, with `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag` and `NEO4J_URI=bolt://neo4j:7687`.
- Configuration without hardcoded values: all settings are read from `.env` / `.env.example` with prefix `RAG_*` (`env_prefix="RAG_"` in `config/settings.py`).
- **API key for endpoint protection**: reads the `RAG_API_KEY` environment variable
  (defined in `.env` or the environment). If defined, REST API endpoints
  require `Authorization: Bearer <key>`. Public routes are `/health`, `/`, `/docs`, `/metrics`.
  Leaving it empty in `.env.example` keeps the API open for local development.

## Structure

```text  
config/                settings (RAG_* / MCP_TRANSPORT)
db/                    PostgreSQL + pgvector models and sessions
rag_agent_tool/
├── ingestion/
│   ├── loaders.py         PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML, URLs
│   ├── preprocessing.py   text normalization
│   ├── chunking.py        cuts by paragraph/sentence with overlap
│   ├── semantic_chunking.py
│   ├── embeddings.py      batch embeddings
│   ├── dedup.py           chunk deduplication
│   ├── ingest.py          pipeline + CLI
│   ├── scrape.py          scraping facade
│   └── scraping/          BFS crawler
├── retrieval/           retrieve, rerank (pgvector), graph_store (Neo4j/SimpleKGPipeline), graph_retrieve (GraphRAG)
├── generation/        deterministic prompt, generator with citations
├── agent/             tools.py (contract), agentic.py (retrieve → grade → rewrite)
├── observability/     JSON logs, request-id, Prometheus metrics (FEATURE)
│   └── metrics.py         business metrics, track_llm_call, record_*
├── utils/             retries with backoff, OpenAI-compatible client, circuit breaker
├── evaluation/        RAG metrics (LLM-as-judge), store (FEATURE)
├── security/          (reserved for auth/rate limit)
api/app.py             FastAPI
Dockerfile              single image (python:3.12-slim)
docker-compose.yml      pgvector + neo4j + rag-api
tests/                 pytest (no credentials)
```

## Local start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # set localhost hosts outside Docker, adjust API key, etc.
```

PostgreSQL must have the `pgvector` extension; `db.init_db()` creates the `chunks`, `cache` and `sessions` tables and the extension if the user has permissions.

MCP Server (stdio):

```bash
python -m rag_agent_tool.server
```

API REST:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/tools
```

## Deployment with Docker

**Code:** `docker-compose.yml`, `api/app.py::lifespan`, `db/session.py::init_db`.

> The PostgreSQL database with pgvector is automatically deployed in a container.

```bash
docker compose up --build
```

Stack services: `pgvector` (PostgreSQL + pgvector on port 5432), `neo4j` (knowledge graph on ports 7687/7474) and `rag-api` (REST API on port 8000), built from the single `Dockerfile` (`python:3.12-slim`). The `rag-api` service uses `.env` (`env_file`) and Compose overrides `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag` and `NEO4J_URI=bolt://neo4j:7687` to point to the Compose services.

Details in [`docs/deployment.md`](docs/deployment.md).

## Ingestion

**Code:** `rag_agent_tool/ingestion/ingest.py::ingest`, `rag_agent_tool/ingestion/ingest.py::reingest`, `rag_agent_tool/ingestion/scrape.py::scrape`, `api/app.py::ingest_source`.

Place files in `RAG_SOURCES_DIR` (`data/sources` by default) and run:

```bash
python -m rag_agent_tool.ingestion.ingest
```

You can also index a specific source or reindex everything:

```bash
python -m rag_agent_tool.ingestion.ingest data/sources/manual.pdf
python -m rag_agent_tool.ingestion.ingest --reingest
```

Or use the API:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "manual.pdf"}'

curl -X POST http://localhost:8000/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "max_depth": 1, "ingest": true}'
```

Formats: PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML and URLs. URLs require
`RAG_ALLOW_WEB=true`; crawling requires `RAG_ALLOW_SCRAPING=true`. Details in
[`docs/ingestion.md`](docs/ingestion.md).

## Tools MCP

**Code:** `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/agent/tools.py::rag_converse`, `rag_agent_tool/agent/tools.py::rag_status`.

| Tool | Parameters | Return |
|---|---|---|
| `rag_retrieve` | `query`, `top_k?`, `source?` | chunks + scores (pgvector) |
| `rag_rerank` | `query`, `top_k?`, `source?` | reordered chunks |
| `rag_answer` | `question`, `top_k?`, `source?`, `session_id?` | response + sources + metadata |
| `rag_converse` | `question`, `top_k?`, `source?`, `history?`, `session_id?` | multi-turn agentic response |
| `rag_reingest` | `source?` | reindexation result |
| `rag_scrape` | `url`, `max_depth?`, `max_pages?`, `save?`, `ingest?` | crawled + ingested pages |
| `rag_status` | - | system state (pgvector) |
| `graph_retrieve` | `query`, `top_k?`, `method?` | entities and relationships from Neo4j graph |
| `graph_answer` | `question`, `top_k?`, `method?` | response grounded in the graph |
| `graph_converse` | `question`, `top_k?`, `method?`, `history?` | agentic conversation over the graph |

Contract details: [`docs/agent.md`](docs/agent.md). Variables:
[`docs/configuration.md`](docs/configuration.md).

## GraphRAG - Knowledge graph with Neo4j

**Code:** `rag_agent_tool/retrieval/graph_store.py`, `rag_agent_tool/retrieval/graph_retrieve.py`.

In addition to vector RAG over pgvector, the system maintains a knowledge graph in Neo4j built with `SimpleKGPipeline` (from `neo4j-graphrag`). The graph captures typed relationships between entities that vector similarity does not retrieve:

- **Construction:** documents from `data/sources` are loaded, split and processed with an LLM to extract nodes (`Documento`, `Procedimiento`, `Sistema`, `Técnica`, `Herramienta`) and relationships (`CONTIENE`, `MENCIÓNA`, `USA`, `DEPENDE_DE`, `APLICA`). `SimpleKGPipeline` generates embeddings, resolves duplicate entities and writes the graph.

- **Query:** the three GraphRAG tools combine three strategies:
  - `VectorRetriever`: vector similarity over graph nodes.
  - `Text2Cypher`: translates the question to Cypher and executes directly in Neo4j.
  - Hybrid: both methods combined with the LLM to generate grounded responses.

```bash
# Launch Neo4j together with PostgreSQL
docker compose up --build -d

# Build/update the graph from documents
python -c "from rag_agent_tool.retrieval.graph_store import build_graph_from_sources; import asyncio; print(asyncio.run(build_graph_from_sources()))"

# Query by vector (semantic search in Neo4j)
graph_retrieve query="forensic analysis" method=vector

# Translate question to Cypher and execute
graph_retrieve query="qué herramientas usa el procedimiento X?" method=text2cypher

# Hybrid: both combined
graph_retrieve query="análisis forense Python" method=hybrid

# Respond with GraphRAG (retriever + LLM)
graph_answer question="¿Cómo se realiza el análisis forense de memoria?"
```

Neo4j configuration in `.env`: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.

## Observability

**Code:** `rag_agent_tool/observability/metrics.py::render_metrics`, `rag_agent_tool/observability/metrics.py::track_tool`.

- Logs structured in JSON by default (standard for MCP stdio, written by **stderr**).
- `request-id` correlated via `contextvars`; echo of header `X-Request-ID`.
- Prometheus metrics in `/metrics` (format `text/plain; version=0.0.4`): counters and histograms of HTTP, retrieval, generation, LLM, embeddings, ingestion, tools, operations and errors.
- Additional business metrics: `rag_llm_tokens_total`, `rag_llm_estimated_cost_usd_total`, `rag_circuit_breaker_state_total`, `rag_degraded_responses_total`, `rag_cache_hits_total`, `rag_cache_misses_total`.

## Tests

**Code:** `tests/fakes.py`, `tests/conftest.py`.

```bash
python -m pytest
```

Tests do not require PostgreSQL or API key: they mockean recovery/generation,
embeddings, BD sessions and HTTP, and check the MCP contract, REST parity,
loaders, idempotency and crawling.

## Compatibility notes

**Code:** `rag_agent_tool/server.py::create_server`, `rag_agent_tool/agent/tools.py::rag_status`.

- Requires `mcp>=2`. In v2 `FastMCP` is called `MCPServer`; the module
  `rag_agent_tool/server.py` uses `MCPServer` maintaining the same role.
- Logs are written by **stderr** to not contaminate the MCP stdio channel.
- `rag_status` returns `degraded` if PostgreSQL is not accessible; the rest of tools return the corresponding error.
- Names `RAG_SCRAPE_MAX_*` and `RAG_SCRAPING_DIR` are still accepted as aliases for `RAG_SCRAPING_MAX_*` and `RAG_SCRAPING_DIR`.

### Context token control

**Code:** `rag_agent_tool/generation/prompt.py::_fit_chunks_to_tokens`, `rag_agent_tool/utils/tokens.py::count_tokens`.

`RAG_MAX_CONTEXT_TOKENS` (default `3000`) limits the total number of tokens
sent to the LLM (retrieved chunks + question + system prompt). If the retrieved context exceeds the budget:

1. Chunks at the end (less relevant) are removed until within the limit.
2. If it still does not fit, the last chunk that enters is truncated.

Additionally, the system prompt instructs the model to respond in an **extremely concise and direct** manner, using the minimum possible number of tokens (without filler or farewells). This avoids long responses unnecessarily consuming output tokens.

## Structured and asynchronous logging

The project uses `logging` from the standard library with **JSON line formatting** (by default) and, optionally, an **asynchronous mode** based on `QueueHandler` + `QueueListener` (pattern from the Python Logging Cookbook).

### Why asynchronous?

File or network handlers can block (I/O, DNS, etc.). In a FastAPI asyncio server or MCP stdio, this would freeze the event loop or the stdio channel. With asynchronous mode:

1. `QueueHandler` writes the record to an in-memory queue (fast, does not block).
2. A `QueueListener` executes its handlers in a dedicated thread (file rotation, stderr).

### Activate asynchronous mode

In `.env`:

```env
RAG_LOG_ASYNC=true
RAG_LOG_FILE=logs/rag.log
RAG_LOG_MAX_BYTES=10485760
RAG_LOG_BACKUP_COUNT=5
```

If `RAG_LOG_ASYNC=true` and `RAG_LOG_FILE` is indicated, records go to a rotated file (10 MB by default, 5 copies) and to `stderr` (level configured by `RAG_LOG_LEVEL`). If no file is indicated, only `stderr` is written.

### Correlated context

Each record includes:

- `request_id` - id of the current request (via `contextvars`, propagated between threads and asyncio).
- `operation`, `component` - business operation and component (injectables with `set_operation` / `set_component`).
- `user`, `ip` - user and IP of the client (injectables with `set_user` / `set_ip`).

Example usage in code:

```python
from rag_agent_tool.observability import (
    get_logger,
    set_request_id,
    reset_request_id,
    set_operation,
    reset_operation,
    set_user,
    reset_ip,
)

logger = get_logger("rag.ingestion")

rid = set_request_id("req-abc")
op = set_operation("ingest")
set_user("jim")
set_ip("192.168.1.10")

try:
    logger.info("Starting ingestion", extra={"source": "manual.pdf"})
finally:
    reset_request_id(rid)
    reset_operation(op)
    reset_user(None)
    reset_ip(None)
```

Logs are always written to **stderr** to not contaminate the MCP stdio channel.

### Endpoint `GET /logs`

Query the last lines of the log from the API:

```bash
# Last 100 lines (by default)
curl http://localhost:8000/logs

# Last 50 lines
curl "http://localhost:8000/logs?lines=50"
```

Response example:

```json
{
  "file": "/app/logs/rag.log",
  "lines": [
    {
      "ts": "2026-12-07T01:45:12.345+00:00",
      "level": "INFO",
      "logger": "rag.api",
      "msg": "http_request",
      "request_id": "a1b2c3d4...",
      "operation": "-",
      "component": "-",
      "user": "-",
      "ip": "-",
      "event": "http_request",
      "method": "GET",
      "path": "/logs",
      "status": 200,
      "duration_ms": 1.23
    }
  ],
  "count": 1
}
```

If `RAG_LOG_FILE` is not defined or the file does not exist, it returns `{"file": null, "lines": [], "count": 0}`.

## Notes

- The API key for endpoint protection is configured via `RAG_API_KEY` environment variable. If set, REST API endpoints require `Authorization: Bearer <key>`. Public routes are `/health`, `/`, `/docs`, `/metrics`. Leaving it empty in `.env.example` keeps the API open for local development.
- The project structure and most technical terms (pgvector, Neo4j, MCP, etc.) remain in English as is standard in the industry.