# Configuración

Toda la configuración se lee desde `.env` o el entorno mediante
`config/settings.py` (pydantic-settings). El prefijo es `RAG_*`, salvo el
transporte MCP (`MCP_TRANSPORT`).

**Código:** `config/settings.py::Settings`, `config/settings.py::get_settings`.

| Variable | Por defecto | Uso |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio`, `sse` o `streamable-http` |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | modelo de chat |
| `RAG_LLM_BASE_URL` | - | endpoint OpenAI-compatible |
| `RAG_LLM_API_KEY` | - | API key del proveedor |
| `RAG_LLM_TEMPERATURE` | `0` | temperatura (0 para determinismo) |
| `RAG_LLM_MAX_TOKENS` | `1024` | límite de salida |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | modelo de embeddings |
| `RAG_EMBEDDING_DIMENSION` | `1536` | dimensión esperada (alias: `RAG_EMBEDDING_DIM`) |
| `RAG_EMBEDDING_BATCH_SIZE` | `64` | textos por llamada de embeddings |
| `RAG_EMBEDDING_BASE_URL` | - | endpoint de embeddings |
| `RAG_EMBEDDING_API_KEY` | - | API key de embeddings |
| `RAG_JUDGE_MODEL` | `gpt-4o-mini` | LLM-as-judge |
| `RAG_DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` | PostgreSQL + pgvector |
| `RAG_COLLECTION_NAME` | `default` | colección lógica |
| `RAG_SOURCES_DIR` | `data/sources` | directorio de fuentes para ingesta masiva |
| `RAG_CHUNK_SIZE` | `1000` | tamaño de chunk |
| `RAG_CHUNK_OVERLAP` | `150` | solapamiento |
| `RAG_DEFAULT_TOP_K` | `5` | top-k por defecto |
| `RAG_MAX_TOP_K` | `50` | límite de top-k |
| `RAG_MAX_CONTEXT_TOKENS` | `3000` | presupuesto máximo de tokens de contexto |
| `RAG_MIN_SCORE` | `0.0` | puntuación mínima de similitud |
| `RAG_CACHE_ENABLED` | `true` | caché de recuperación |
| `RAG_CACHE_TTL_SECONDS` | `300` | TTL de caché |
| `RAG_RERANK_ENABLED` | `false` | activa el reranking con LLM |
| `RAG_RERANK_MODEL` | `gpt-4o-mini` | modelo de reranking |
| `RAG_RERANK_TOP_K` | `10` | candidatos considerados para reranking |
| `RAG_RERANK_THRESHOLD` | `0.5` | puntuación mínima tras el reranking |
| `RAG_ALLOW_WEB` | `false` | permite cargar URLs |
| `RAG_ALLOW_SCRAPING` | `false` | permite `rag_scrape` |
| `RAG_SCRAPING_MAX_DEPTH` | `2` | profundidad BFS (alias: `RAG_SCRAPE_MAX_DEPTH`) |
| `RAG_SCRAPING_MAX_PAGES` | `25` | páginas máximas (alias: `RAG_SCRAPE_MAX_PAGES`) |
| `RAG_SCRAPING_TIMEOUT` | `30` | timeout HTTP por página |
| `RAG_SCRAPING_DIR` | `data/scraped` | destino de páginas guardadas (alias: `RAG_SCRAPE_DIR`) |
| `RAG_SCRAPING_USER_AGENT` | `mcp-rag-tool/1.0` | User-Agent de scraping y URLs |
| `RAG_AGENTIC_ENABLED` | `false` | activa el bucle agéntico |
| `RAG_AGENTIC_MAX_STEPS` | `3` | pasos máximos |
| `RAG_AGENTIC_HITL` | `false` | pausa HITL (pausa humana) |
| `RAG_SESSION_ENABLED` | `false` | persiste los turnos de `converse`/HITL en la tabla `sessions` |
| `RAG_SESSION_MAX_TURNS` | `50` | mensajes máximos conservados por sesión |
| `RAG_REQUEST_TIMEOUT_SECONDS` | `30` | timeout HTTP (web/scraping) |
| `RAG_LLM_MAX_RETRIES` | `3` | reintentos del LLM/embeddings |
| `RAG_RETRY_BACKOFF_SECONDS` | `0.5` | backoff base |
| `RAG_LLM_TIMEOUT_SECONDS` | `120` | timeout de llamadas al LLM |
| `RAG_EMBEDDING_TIMEOUT_SECONDS` | `60` | timeout de llamadas de embeddings |
| `RAG_LOG_FORMAT` | `json` | `json` o `text` |
| `RAG_LOG_LEVEL` | `INFO` | nivel de logs |
| `RAG_METRICS_ENABLED` | `true` | expone `GET /metrics` (Prometheus); `false` deshabilita |

### Neo4j / GraphRAG

| Variable | Por defecto | Uso |
|---|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` | URI de conexión Bolt |
| `NEO4J_USER` | `neo4j` | usuario de autenticación |
| `NEO4J_PASSWORD` | `password` | contraseña de autenticación |

Configuración del servicio Neo4j en `docker-compose.yml`: imagen `neo4j:5.26`, puertos 7687 (Bolt) y 7474 (Browser), healthcheck con `cypher-shell`.

Copia `.env.example` a `.env` y ajusta los valores del despliegue.

## Notas de comportamiento

**Código:** `rag_agent_tool/utils/llm.py::get_llm_client`, `api/app.py::_http_errors`.

- **Logs**: con `RAG_LOG_FORMAT=json` (por defecto) los eventos se emiten como una línea JSON por evento a **stderr**, para no contaminar el canal stdio del servidor MCP. Con `RAG_LOG_FORMAT=text` se usa formato legible para desarrollo.
- **Circuit breaker**: `LLMClient` implementa un circuit breaker con estados closed / open / half-open. Tras 5 fallos consecutivos se abre durante 30 segundos y rechaza llamadas al LLM con `OpenAIError` ("Circuit breaker abierto"). Las transiciones de estado se registran en la métrica `rag_circuit_breaker_state_total`.
- **Métricas deshabilitadas**: con `RAG_METRICS_ENABLED=false`, `GET /metrics` devuelve `404`.
- **Endpoints de error**: `OpenAIError` (proveedor LLM) se mapea a `502`; excepciones no controladas se mapean a `500` con logging completo; `FileNotFoundError` → `404`; `PermissionError` → `403`; `ValueError`/`TypeError`/`IsADirectoryError` → `422`.

## Resolución de fuentes

Una fuente de `POST /ingest`, `rag_reingest` o del CLI puede ser:

1. una URL `http(s)` (requiere `RAG_ALLOW_WEB=true`);
2. una ruta absoluta o relativa al directorio de trabajo;
3. un nombre relativo a `RAG_SOURCES_DIR`;
4. un directorio, que se recorre recursivamente buscando extensiones soportadas.
