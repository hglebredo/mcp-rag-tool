# Contrato de tools y servidor MCP

## Servidor

- Módulo: `rag_agent_tool/server.py`.
- SDK: `mcp.server.mcpserver.MCPServer` (equivalente a `FastMCP` en el SDK v2).
- Transporte: `MCP_TRANSPORT` (`stdio` por defecto).
- Arranque: `python -m rag_agent_tool.server`.

Cada tool se registra desde la función tipada de `rag_agent_tool/agent/tools.py`;
la API REST (`GET /tools`) enumera ese mismo registro, por lo que nombre,
descripción y JSON Schema no se duplican.

## Tools

### `rag_retrieve(query, top_k?, source?)`

Recupera fragmentos por similitud coseno.

```json
{
  "query": "¿qué transporte usa el servidor?",
  "chunks": [
    {"id": 1, "source": "manual.pdf", "content": "...", "score": 0.91, "metadata": {}}
  ]
}
```

### `rag_rerank(query, top_k?, source?)`

Devuelve fragmentos reordenados. La implementación base conserva el orden
semántico; el reranker externo se añadirá en FEAT004.

### `rag_answer(question, top_k?, source?, session_id?)`

Generación determinista (temperatura 0) con prompt anti-alucinación y citas `[n]`.

```json
{
  "question": "¿qué transporte usa el servidor?",
  "answer": "El transporte por defecto es stdio [1].",
  "sources": [{"index": 1, "source": "manual.pdf", "score": 0.91, "chunk_id": 1}],
  "metadata": {"model": "gpt-4o-mini", "chunks": 1, "temperature": 0},
  "session_id": null
}
```

### `rag_converse(question, top_k?, source?, history?, session_id?)`

Bucle `retrieve → grade → rewrite` si `RAG_AGENTIC_ENABLED=true`; si está
deshabilitado responde como `rag_answer` y marca `agentic.enabled=false`.

### `rag_reingest(source?)`

Reindexa una fuente concreta o todas las fuentes de la colección actual. Cada
reindexación reemplaza los chunks de la fuente y vacía la caché. Si la colección
está vacía y no se indica `source`, intenta indexar `RAG_SOURCES_DIR`.

### `rag_scrape(url, max_depth?, max_pages?, save?, ingest?)`

Rastreo BFS con `httpx` + BeautifulSoup, limitado al mismo dominio. Requiere
`RAG_ALLOW_SCRAPING=true`. El timeout por página es `RAG_SCRAPING_TIMEOUT`.

### `rag_status()`

Estado del sistema: versión, transporte, tools registradas, conexión a la BD y
configuración activa. Devuelve `degraded` si la BD no responde.

## API REST

- `GET /tools`: nombre, descripción e `input_schema` de cada tool.
- `GET /status`: mismo resultado que `rag_status`.
- `POST /tools/{name}/invoke` con `{"arguments": {...}}`: ejecuta la tool.
- `POST /ingest` con `{"source": "..."}`: indexa una fuente o directorio.
- `POST /scrape` con `{"url": "...", "max_depth?": 0, "max_pages?": 0,
  "save?": false, "ingest?": false}`: rastrea e indexa opcionalmente.
