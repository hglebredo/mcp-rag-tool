# Configuración

Toda la configuración se lee desde `.env` o el entorno mediante
`config/settings.py` (pydantic-settings). El prefijo es `RAG_*`, salvo el
transporte MCP (`MCP_TRANSPORT`).

| Variable | Por defecto | Uso |
|---|---|---|
| `MCP_TRANSPORT` | `stdio` | `stdio`, `sse` o `streamable-http` |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | modelo de chat |
| `RAG_LLM_BASE_URL` | — | endpoint OpenAI-compatible |
| `RAG_LLM_API_KEY` | — | API key del proveedor |
| `RAG_LLM_TEMPERATURE` | `0` | temperatura (0 para determinismo) |
| `RAG_LLM_MAX_TOKENS` | `1024` | límite de salida |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | modelo de embeddings |
| `RAG_EMBEDDING_DIM` | `1536` | dimensión esperada |
| `RAG_EMBEDDING_BASE_URL` | — | endpoint de embeddings |
| `RAG_EMBEDDING_API_KEY` | — | API key de embeddings |
| `RAG_JUDGE_MODEL` | `gpt-4o-mini` | LLM-as-judge (FEAT008) |
| `RAG_DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` | PostgreSQL + pgvector |
| `RAG_COLLECTION_NAME` | `default` | colección lógica |
| `RAG_CHUNK_SIZE` | `1000` | tamaño de chunk |
| `RAG_CHUNK_OVERLAP` | `150` | solapamiento |
| `RAG_DEFAULT_TOP_K` | `5` | top-k por defecto |
| `RAG_MAX_TOP_K` | `50` | límite de top-k |
| `RAG_CACHE_ENABLED` | `true` | caché de recuperación |
| `RAG_CACHE_TTL_SECONDS` | `300` | TTL de caché |
| `RAG_ALLOW_WEB` | `false` | permite cargar URLs |
| `RAG_ALLOW_SCRAPING` | `false` | permite `rag_scrape` |
| `RAG_SCRAPE_MAX_DEPTH` | `2` | profundidad BFS |
| `RAG_SCRAPE_MAX_PAGES` | `25` | páginas máximas |
| `RAG_SCRAPE_DIR` | `data/scraped` | destino de páginas guardadas |
| `RAG_AGENTIC_ENABLED` | `false` | activa el bucle agéntico |
| `RAG_AGENTIC_MAX_STEPS` | `3` | pasos máximos |
| `RAG_AGENTIC_HITL` | `false` | pausa HITL (FEAT007) |
| `RAG_SESSION_ENABLED` | `false` | persistencia de sesiones |
| `RAG_REQUEST_TIMEOUT_SECONDS` | `30` | timeout HTTP/LLM |
| `RAG_MAX_RETRIES` | `3` | reintentos |
| `RAG_RETRY_BACKOFF_SECONDS` | `0.5` | backoff base |
| `RAG_LOG_FORMAT` | `json` | `json` o `text` |
| `RAG_LOG_LEVEL` | `INFO` | nivel de logs |

Copia `.env.example` a `.env` y ajusta los valores del despliegue.
