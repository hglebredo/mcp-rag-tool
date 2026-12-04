# MCP RAG Tool

Servidor **MCP (stdio)** con RAG incorporado y las 7 tools del contrato `FEAT001`:
`rag_retrieve`, `rag_rerank`, `rag_answer`, `rag_converse`, `rag_reingest`, `rag_scrape` y `rag_status`.

El mismo contrato se expone por **API REST** (`GET /tools`), reutilizando las funciones
tipadas de `rag_agent_tool/agent/tools.py`. El transporte MCP por defecto es `stdio` y
se controla con `MCP_TRANSPORT`.

## Estado de esta fase

Implementada la fase **FEAT001 + US001**:

- Servidor MCP vía SDK de Python (`MCPServer`, antiguo `FastMCP`) en `rag_agent_tool/server.py`.
- Contrato único de tools, con firmas tipadas, docstrings y `@track_tool`.
- Recuperación semántica con pgvector, respuesta determinista con citas y modo agéntico básico.
- Ingesta multi-formato y scraping BFS como base para las siguientes features.
- API REST mínima con `GET /tools`, `GET /status` y `POST /tools/{name}/invoke`.
- Tests de contrato, MCP y del caso de uso US001.

## Estructura

```
config/                settings (RAG_* / MCP_TRANSPORT)
db/                    modelos y sesiones PostgreSQL + pgvector
rag_agent_tool/
├── agent/             tools.py (contrato), agentic.py (bucle), server.py
├── ingestion/         loaders, chunking, ingest, scrape
├── retrieval/         retrieve, rerank
├── generation/        prompt determinista, generator con citas
├── observability/     logs JSON, request-id, métricas opcionales
├── utils/             reintentos con backoff, cliente OpenAI-compatible
├── evaluation/        (reservado para FEAT008)
└── security/          (reservado para auth/rate limit)
api/app.py             FastAPI
tests/                 pytest (sin credenciales reales)
```

## Arranque local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # ajustar RAG_DATABASE_URL, API key, etc.
```

PostgreSQL debe tener la extensión `pgvector`; `db.init_db()` crea las tablas
`chunks`, `cache` y `sessions` y la extensión si el usuario tiene permisos.

Servidor MCP (stdio):

```bash
python -m rag_agent_tool.server
```

API REST:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/tools
```

## Tools MCP

| Tool | Parámetros | Retorno |
|---|---|---|
| `rag_retrieve` | `query`, `top_k?`, `source?` | chunks + scores |
| `rag_rerank` | `query`, `top_k?`, `source?` | chunks reordenados |
| `rag_answer` | `question`, `top_k?`, `source?`, `session_id?` | respuesta + fuentes + metadatos |
| `rag_converse` | `question`, `top_k?`, `source?`, `history?`, `session_id?` | respuesta agéntica multi-turno |
| `rag_reingest` | `source?` | resultado de reindexado |
| `rag_scrape` | `url`, `max_depth?`, `max_pages?`, `save?`, `ingest?` | páginas arrastradas + ingestadas |
| `rag_status` | — | estado del sistema |

Detalle del contrato: [`docs/agent.md`](docs/agent.md). Variables: [`docs/configuration.md`](docs/configuration.md).

## Tests

```bash
python -m pytest
```

Los tests no requieren PostgreSQL ni API key: mockean recuperación/generación y
comprueban el contrato MCP, la paridad con REST y el flujo de US001.

## Notas de compatibilidad

- Requiere `mcp>=2` (SDK actual). En v2 `FastMCP` se llama `MCPServer`; el módulo
  `rag_agent_tool/server.py` usa `MCPServer` manteniendo el mismo rol.
- Los logs se escriben por **stderr** para no contaminar el canal stdio de MCP.
- `rag_status` devuelve `degraded` si PostgreSQL no está accesible; el resto de
  tools devuelven el error correspondiente.
