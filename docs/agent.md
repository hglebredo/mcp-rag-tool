# Contrato de tools y servidor MCP

## Servidor

**Código:** `rag_agent_tool/server.py::create_server`.

- Módulo: `rag_agent_tool/server.py`.
- SDK: `mcp.server.mcpserver.MCPServer` (equivalente a `FastMCP` en el SDK v2).
- Transporte: `MCP_TRANSPORT` (`stdio` por defecto).
- Arranque: `python -m rag_agent_tool.server`.

Cada tool se registra desde la función tipada de `rag_agent_tool/agent/tools.py`; la API REST (`GET /tools`) enumera ese mismo registro, por lo que nombre, descripción y JSON Schema no se duplican.

## Tools

**Código:** `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/agent/tools.py::rag_converse`, `rag_agent_tool/agent/tools.py::rag_status`.

### `rag_retrieve(query, top_k?, source?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/retrieval/retrieve.py::retrieve`.

Recupera fragmentos por similitud coseno (pgvector), con caché y filtro `min_score`.

```json
{
  "query": "¿qué transporte usa el servidor?",
  "chunks": [
    {"id": 1, "source": "manual.pdf", "content": "...", "score": 0.91, "metadata": {}}
  ]
}
```

### `rag_rerank(query, top_k?, source?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_rerank`, `rag_agent_tool/retrieval/rerank.py::rerank`.

Devuelve fragmentos reordenados. Cuando `RAG_RERANK_ENABLED=false` (por defecto) conserva el orden semántico de `retrieve`. Cuando está activado, puntúa todos los fragmentos en una única llamada batch al LLM (O(1) en lugar de O(n)) y filtra por `RAG_RERANK_THRESHOLD`.

```json
{
  "query": "...",
  "chunks": [
    {"id": 1, "source": "manual.pdf", "content": "...", "score": 0.91, "metadata": {}}
  ]
}
```

### `rag_answer(question, top_k?, source?, session_id?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_answer`, `rag_agent_tool/generation/generation.py::Generator`.

Generación determinista (temperatura 0) con prompt anti-alucinación y citas `[n]`. Recupera chunks si no se pasan, y cachea la respuesta con clave `gen:<sha256>`.

```json
{
  "question": "¿qué transporte usa el servidor?",
  "answer": "El transporte por defecto es stdio [1].",
  "sources": [{"index": 1, "source": "manual.pdf", "score": 0.91, "chunk_id": 1}],
  "context_chunks": [...],
  "model": "gpt-4o-mini",
  "cached": false,
  "temperature": 0,
  "session_id": null
}
```

### `rag_converse(question, top_k?, source?, history?, session_id?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_converse`, `rag_agent_tool/agent/agentic.py::converse`.

Si `RAG_AGENTIC_ENABLED=false`, responde como `rag_answer` y marca `agentic.enabled=false`. Si está habilitado, ejecuta el bucle agéntico `retrieve → grade → rewrite → answer` con límite de pasos (`RAG_AGENTIC_MAX_STEPS`) y degradación elegante (`degraded: true` si se alcanza el límite sin respuesta suficiente).

Con `hitl=true` (o `RAG_AGENTIC_HITL=true`) el bucle pausa antes de generar: devuelve `pending_approval: true` y un `PendingApproval` serializable; la respuesta solo se genera tras `resume_agentic(state, decision)` (aprobar / rechazar / editar).

**Código HITL:** `rag_agent_tool/agent/agentic.py::resume_agentic`, `rag_agent_tool/agent/hitl.py::HumanDecision`.

### `rag_reingest(source?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_reingest`, `rag_agent_tool/ingestion/ingest.py::reingest`.

Reindexa una fuente concreta o todas las fuentes de la colección actual. Cada reindexación reemplaza los chunks de la fuente e invalida la caché expirada (no vacía toda la caché). Si la colección está vacía y no se indica `source`, intenta indexar `RAG_SOURCES_DIR`.

### `rag_scrape(url, max_depth?, max_pages?, save?, ingest?)`

**Código:** `rag_agent_tool/agent/tools.py::rag_scrape`, `rag_agent_tool/ingestion/scrape.py::scrape`.

Rastreo BFS con `httpx` + BeautifulSoup, limitado al mismo dominio. Requiere `RAG_ALLOW_SCRAPING=true`. El timeout por página es `RAG_SCRAPING_TIMEOUT` y el User-Agent `RAG_SCRAPING_USER_AGENT`. Con `save=true` escribe el texto en `RAG_SCRAPING_DIR`; con `ingest=true` lo indexa.

### `rag_status()`

**Código:** `rag_agent_tool/agent/tools.py::rag_status`.

Estado del sistema: versión, transporte, tools registradas (10), conexión a la BD (chunks de la colección) y configuración activa. Devuelve `degraded` si la BD no responde.

### GraphRAG - Neo4j

**Código:** `rag_agent_tool/retrieval/graph_store.py`, `rag_agent_tool/retrieval/graph_retrieve.py`.

#### `graph_retrieve(query, top_k?, method?)`

Recupera entidades y relaciones del grafo de conocimiento Neo4j. Tres métodos:
- **vector**: VectorRetriever similitud sobre nodos del grafo.
- **text2cypher**: Text2Cypher traduce la pregunta a Cypher.
- **hybrid** (por defecto): ambos combinados.

```json
{
  "query": "forensic analysis",
  "method": "hybrid",
  "vector_results": [
    {"id": 1, "label": "Procedimiento", "properties": {"name": "Análisis forense"}, "score": 0.87, "type": "vector"}
  ],
  "cypher_query": "MATCH (p:Procedimiento)-[:USA]->(h:Herramienta) WHERE p.name CONTAINS 'foren' RETURN h",
  "cypher_results": [
    {"properties": {"name": "Volatility", "type": "Herramienta"}, "type": "cypher_result"}
  ]
}
```

#### `graph_answer(question, top_k?, method?)`

Responde una pregunta consultando el grafo. Combina VectorRetriever + Text2Cypher con un LLM para generar respuestas fundamentadas en las relaciones tipadas del grafo. Devuelve `answer`, `graph_context` y `model`.

#### `graph_converse(question, top_k?, method?, history?)`

Conversación agéntica sobre el grafo de conocimiento Neo4j. Mantiene historial de mensajes y consulta el grafo en cada turno con los mismos métodos que `graph_retrieve`.

## API REST

**Código:** `api/app.py::ingest_source`, `api/app.py::scrape_url`, `api/app.py::answer_endpoint`, `api/app.py::answer_resume`.

| Endpoint | Método | Descripción |
|---|---|---|
| `/tools` | GET | nombre, descripción e `input_schema` de cada tool |
| `/status` | GET | mismo resultado que `rag_status` |
| `/health` | GET | healthcheck activo; devuelve `status: degraded` en el body con HTTP 200 cuando algún subsistema no responde (ver `rag_status`) |
| `/metrics` | GET | métricas Prometheus (`text/plain; version=0.0.4`); desactivable con `RAG_METRICS_ENABLED=false` |
| `/sources` | GET | formatos soportados, directorio de fuentes y flags web/scraping |
| `/cache/stats` | GET | estadísticas de caché (entries, total_hits, enabled, ttl_seconds) |
| `/cache` | DELETE | purga la caché completa o las claves con prefijo (`retrieve:`, `gen:`) |
| `/logs` | GET | últimas N líneas del archivo de log (`lines`, 1-1000) |
| `/sessions` | GET | estadísticas globales o turnos de una `session_id` |
| `/tools/{name}/invoke` | POST | ejecuta una tool MCP con `{"arguments": {...}}` |
| `/ingest` | POST | `{"source": "..."}`: indexa una fuente o directorio |
| `/scrape` | POST | `{"url": "...", ...}`: rastrea e indexa opcionalmente |
| `/retrieve` | POST | `{"query": "...", ...}`: recuperación semántica (opcional `rerank`) |
| `/answer` | POST | `{"question": "...", ...}`: generación (opcional `agentic`, `hitl`) |
| `/answer/resume` | POST | `{"pending": {...}, "approved": bool, ...}`: reanuda HITL |
| `/evaluate` | POST | `{"question": "...", ...}`: pipeline RAG + métricas LLM-as-judge |

## Manejo de errores

**Código:** `api/app.py::_http_errors`.

- `404` recurso no encontrado (fuente inexistente, tool desconocida).
- `403` capacidad deshabilitada (`RAG_ALLOW_WEB` / `RAG_ALLOW_SCRAPING`).
- `422` parámetros o fuente inválidos (`ValueError`, `TypeError`, `IsADirectoryError`).
- `502` error del proveedor LLM (`OpenAIError`).
- `500` error interno no controlado, con logging completo (nunca 500 crudo).
- Todos los errores de la API se registran en `rag_errors_total` (clasificados por `kind`) y devuelven JSON consistente.

## Resiliencia

**Código:** `rag_agent_tool/utils/retry.py::with_retry`, `rag_agent_tool/utils/llm.py::get_llm_client`.

- Reintentos con backoff exponencial + jitter en llamadas al LLM y embeddings (`RAG_LLM_MAX_RETRIES`, `RAG_RETRY_BACKOFF_SECONDS`).
- Detección de errores transitorios por tipo de excepción (`RateLimitError`, `APIConnectionError`, `APIStatusError`) y por mensaje (429, 503, timeout…).
- **Circuit breaker** (`LLMClient`): estados closed / open / half-open; tras `failure_threshold` fallos consecutivos se abre y rechaza llamadas durante `recovery_timeout`; las transiciones se registran en `rag_circuit_breaker_state_total`.
- Errores inesperados del proveedor se envuelven en `OpenAIError` para que el resto del sistema atrape una sola familia de excepciones.

## Observabilidad

**Código:** `rag_agent_tool/observability/metrics.py::render_metrics`, `rag_agent_tool/observability/metrics.py::track_tool`.

- Logs estructurados en JSON por defecto (estándar para MCP stdio, escritos por **stderr**).
- `request-id` correlacionado mediante `contextvars`; echo de cabecera `X-Request-ID`.
- Métricas de negocio: `rag_llm_tokens_total`, `rag_llm_estimated_cost_usd_total`, `rag_degraded_responses_total`, `rag_cache_hits_total`, `rag_cache_misses_total`.
- Decorador `@track_llm_call(component)` para instrumentar llamadas al LLM con tokens y coste estimado.
- Helpers `record_tokens`, `record_estimated_cost`, `record_degraded`, `record_cache_hit`, `record_cache_miss`, `record_circuit_breaker`.

## Epílogo

**Código:** `config/settings.py::get_settings`, `config/settings.py::Settings`, `rag_agent_tool/agent/agentic.py::rag_answer_agentic`, `rag_agent_tool/agent/agentic.py::converse`, `rag_agent_tool/generation/generation.py::Generator`, `api/app.py::answer_endpoint`, `rag_agent_tool/retrieval/retrieve.py::retrieve`, `tests/conftest.py::settings_env`.

### `get_settings()`: el puente entre comunidades (tests HITL ↔ generación/REST/docs)?"

- **Hallazgo:** `get_settings()` (`config/settings.py:143`) es el **god node** de grado 54 y el mayor **bridge de la solución** (betweenness ≈ 0.123).
- **Ponte:** el salto `get_settings() --calls--> Settings` (`config/settings.py:144`) conecta el hub de configuración con el objeto `Settings`, y de ahí con el loop agéntico (HITL), la generación determinista, la recuperación, la API REST y los tools MCP.
- **Por qué se ve entre "tests HITL" y "generación/REST/docs":** un único punto de lectura de entorno (`RAG_*`) alimenta al loop agéntico (pausa/resume), a la generación y a los endpoints REST, de modo que cualquier ajuste de configuración se propaga a esas comunidades a través suyo.

Notas _from the run_:

- Build final: 964 nodos · 2,151 edges · 38 comunidades (94% EXTRACTED · 6% INFERRED).
- Advertencias de integridad reportadas: 186 dangling-endpoint edges y 1 self-loop (no bloqueantes).  
