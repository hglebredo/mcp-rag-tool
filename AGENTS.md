# AGENTS.md

**MCP RAG Tool** - Model Context Protocol server with RAG capabilities.

This file provides guidance for AI agents that want to interact with or extend this MCP server.

## 🤖 Agent Quickstart

### Connecting to the MCP

This server implements the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) for agent communication. Agents can connect via:

- **STDIO**: `python -m rag_agent_tool.server`
- **HTTP**: `uvicorn api.app:app --host 0.0.0.0 --port 8000`

### Authentication

The API protects endpoints with an optional API key. Agents must:

1. Set `RAG_API_KEY` in the environment (or leave empty for development mode)
2. Include `Authorization: Bearer <key>` header on protected endpoints
3. Public routes (no auth required): `/health`, `/`, `/docs`, `/metrics`

### Available Tools (via REST API)

Agents can invoke the following tools through the REST API:

| Endpoint | Description |
|---|---|
| `GET /tools` | List registered tools and their schemas |
| `POST /ingest` | Ingest a new source document |
| `POST /scrape` | Scrape and ingest a URL |
| `GET /status` | Get system status (pgvector, tools, config) |
| `POST /retrieve` | Retrieve semantic chunks for a query |
| `POST /answer` | Answer a question using the RAG pipeline |
| `POST /evaluate` | Run RAG evaluation metrics |
| `GET /sessions` | Manage session statistics |

### Example Agent Pattern (Python)

```python
import requests
import os

API_KEY = os.getenv("RAG_API_KEY", "")
BASE_URL = "http://localhost:8000"

headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

# List available tools
resp = requests.get(f"{BASE_URL}/tools", headers=headers)
tools = resp.json()

# Ingest a document
resp = requests.post(f"{BASE_URL}/ingest", 
                     headers=headers,
                     json={"source": "data/sources/manual.pdf"})

# Answer a question
resp = requests.post(f"{BASE_URL}/answer",
                     headers=headers,
                     json={"question": "¿Qué dice el documento sobre X?"})
```

### Agentic Mode

The server supports an optional **agentic loop** (`RAG_AGENTIC_ENABLED=true`) that implements:

- `retrieve → grade → rewrite` cycle with configurable steps (`RAG_AGENTIC_MAX_STEPS`)
- **Human-in-the-loop (HITL)** support via `RAG_AGENTIC_HITL=true`
- Multi-turn conversations with history tracking

Enable with:
```bash
export RAG_AGENTIC_ENABLED=true
export RAG_AGENTIC_MAX_STEPS=3
export RAG_AGENTIC_HITL=true
```

### Safety & Limitations

- **No hardcoded credentials**: All secrets read from `.env` / environment
- **API key optional**: Leaving `RAG_API_KEY` empty keeps the API open for development
- **Rate limiting**: Not implemented yet; agents should handle 429 errors gracefully
- **Timeouts**: Configurable via `RAG_LLM_TIMEOUT_SECONDS`, `RAG_EMBEDDING_TIMEOUT_SECONDS`
- **Circuit breaker**: Enabled by default (`RAG_LLM_MAX_RETRIES=3`, `RAG_RETRY_BACKOFF_SECONDS=0.5`)

### Development for Agents

If you're building a new agent that interacts with this MCP:

1. **Start local**: `python -m rag_agent_tool.server`
2. **Test authentication**: Verify `/tools` endpoint with/without `RAG_API_KEY`
3. **Use the fakes**: Tests use `tests/fakes.py` - mimic these patterns
4. **Check OpenAPI**: Visit `http://localhost:8000/docs` for the full API schema
5. **Respect .env**: Never hardcode `RAG_API_KEY` or other secrets

### Directory Structure (relevant for agents)

```
config/           # Settings (RAG_* env vars)
api/app.py        # FastAPI entry point
agents/           # Example agents and scripts (this folder)
db/               # PostgreSQL + pgvector models
rag_agent_tool/   # Core library
  ├── agent/      # Agentic loop implementation
  ├── ingestion/  # Document loaders & pipeline
  ├── retrieval/  # Vector search, rerank, graph
  ├── generation/ # Prompt templates, LLM wrapper
  ├── observability/ # Logging, metrics, request IDs
  └── server.py   # MCP stdio server entry point
```

### Running the Test Suite (for agent developers)

```bash
python -m pytest  # 211 tests pass (15 fail due to missing Neo4j)
python -m pytest tests/ -k "api or auth or health"  # API-specific tests
```

### Need Help?

- Check `[docs/agent.md](docs/agent.md)` for deeper agent integration guides
- Review `[docs/configuration.md](docs/configuration.md)` for all `RAG_*` variables
- Open an issue if you need additional agent capabilities

---

*This file was generated as part of the MCP RAG Tool security and documentation initiative.*