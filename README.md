# MCP RAG Tool

La herramienta `mcp-rag-tool` es un servidor MCP (Model Context Protocol) con API REST integrada que implementa un pipeline RAG completo sobre _PostgreSQL/pgvector_.

El sistema expone siete herramientas: `rag_retrieve`, `rag_rerank`, `rag_answer`, `rag_converse`, `rag_reingest`, `rag_scrape` y `rag_status`. Permiten recuperar fragmentos semánticos, reordenarlos con reranking LLM-as-judge, generar respuestas deterministas citando fuentes, mantener conversaciones multi-turno, ingerir múltiples formatos (PDF, DOCX, CSV, XLSX, HTML, MD), scrapear páginas web en anchura y consultar el estado del sistema. El pipeline de ingesta cubre la carga, preprocesamiento, deduplicación, chunking con solapamiento, generación de embeddings y persistencia; el bucle agéntico opcional implementa un ciclo retrieve → grade → rewrite con límite configurable y soporte para human-in-the-loop (HITL).

## Características en este momento del desarrollo

- Servidor MCP vía SDK de Python (`MCPServer`, antiguo `FastMCP`) en `rag_agent_tool/server.py`.
- Contrato único de tools, con firmas tipadas, docstrings y `@track_tool`.
- Recuperación semántica con pgvector, respuesta determinista con citas y modo agéntico básico.
- Ingesta multi-formato: PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML y URLs.
- Preprocesado, deduplicación, chunking con solapamiento (y chunking semántico opcional).
- Scraping BFS con límites de profundidad/páginas, guardado e indexado.
- Ingesta idempotente: reemplaza chunks y limpia la caché.
- **Circuit breaker** para llamadas LLM (`LLMClient` con estados closed/open/half-open, registro de transiciones y detección de errores transitorios por tipo de excepción y mensaje).
- **Métricas de negocio**: tokens (prompt/completion), coste estimado en USD, estado del circuit breaker, respuestas degradadas y caché hits/misses por capa.
- Decorador `@track_llm_call(component)` para instrumentar llamadas al LLM con tokens y coste.
- Helper `record_*` (`record_tokens`, `record_estimated_cost`, `record_degraded`, `record_cache_hit`, `record_cache_miss`, `record_circuit_breaker`) para instrumentación manual.
- API REST con `POST /ingest`, `POST /scrape`, `GET /tools`, `GET /status`, `GET /health`, `GET /metrics`, `GET /sources`, `GET /cache/stats`, `GET /sessions`, `POST /evaluate`, `POST /retrieve`, `POST /answer`, `POST /answer/resume` y `POST /tools/{name}/invoke`.
- Manejo de errores en API: `OpenAIError` → 502, `FileNotFoundError` → 404, `PermissionError` → 403, `ValueError`/`TypeError` → 422, excepciones no controladas → 500 con logging completo.
- Reintentos con backoff ante errores transitorios (429/5xx/timeouts) en llamadas al LLM y de embeddings, con configuración `RAG_LLM_MAX_RETRIES`, `RAG_LLM_TIMEOUT_SECONDS` y `RAG_EMBEDDING_TIMEOUT_SECONDS`.
- Tests de contrato, MCP, ingesta, evaluación, observabilidad, resiliencia y del caso de uso US001/US002/US010/US011.
- Despliegue con Docker multi-capa: `Dockerfile` (`python:3.12-slim`) y `docker-compose.yml` con `pgvector` (5432), `rag-api` (puerto 8000) y las capas `rag-agent`, `rag-retrieval`, `rag-ingest`, `rag-generation`; los servicios usan `env_file: .env` y `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag`.
- Configuración sin hardcode (FEAT013/US013): toda la configuración se lee desde `.env` / `.env.example` con prefijo `RAG_*` (`env_prefix="RAG_"` en `config/settings.py`).

## Estructura

```text
config/                settings (RAG_* / MCP_TRANSPORT)
db/                    modelos y sesiones PostgreSQL + pgvector
rag_agent_tool/
├── ingestion/
│   ├── loaders.py         PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML, URLs
│   ├── preprocessing.py   normalización de texto
│   ├── chunking.py        cortes por párrafo/frase con solapamiento
│   ├── semantic_chunking.py
│   ├── embeddings.py      embeddings por lotes
│   ├── dedup.py           deduplicación de chunks
│   ├── ingest.py          pipeline + CLI
│   ├── scrape.py          fachada de scraping
│   └── scraping/          crawler BFS
├── retrieval/         retrieve, rerank (clase RetrievalCache encapsula la caché)
├── generation/        prompt determinista, generator con citas
├── agent/             tools.py (contrato), agentic.py (bucle retrieve → grade → rewrite)
├── observability/     logs JSON, request-id, métricas Prometheus (FEAT009)
│   └── metrics.py         métricas de negocio, track_llm_call, record_*
├── utils/             reintentos con backoff, cliente OpenAI-compatible, circuit breaker
├── evaluation/        métricas RAG (LLM-as-judge), store (FEAT008)
└── security/          (reservado para auth/rate limit)
api/app.py             FastAPI (manejo de errores con métricas, respuestas JSON consistentes)
Dockerfile              imagen única (python:3.12-slim)
docker-compose.yml      pgvector + rag-api, rag-agent, rag-retrieval, rag-ingest, rag-generation
tests/                 pytest (sin credenciales reales)
```

## Arranque local

> Requiere Base de Datos PostgreSQL con `pgvector` instalado.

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

## Despliegue con Docker

> La Base de Datos PostgreSQL con pgvector se despliega en contenedor automáticamente.

```bash
docker compose up --build
```

Servicios del stack: `pgvector` (PostgreSQL + pgvector en el puerto 5432),
`rag-api` (API REST en el puerto 8000) y las capas `rag-agent`,
`rag-retrieval`, `rag-ingest` y `rag-generation`, construidas desde el
`Dockerfile` único (`python:3.12-slim`). Los servicios usan `.env`
(`env_file`) y `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag`.

Detalle en [`docs/deployment.md`](docs/deployment.md).

## Despliegue rápido con Docker

El proyecto incluye un `Dockerfile` **multietapa** (builder + runtime) y un
`docker-compose.yml` que levanta la app FastAPI junto a PostgreSQL con pgvector
en un solo comando.

```bash
# 1. Copia el ejemplo de variables de entorno y ajusta lo que necesites
copy .env.example .env          # Windows
# cp .env.example .env          # Linux/macOS

# 2. Construye las imágenes y levanta los servicios
docker compose up --build

# 3. La API REST queda en http://localhost:8000
curl http://localhost:8000/tools

### Inicialización de la base de datos

El servicio `db` monta `docker/init.sql` en `/docker-entrypoint-initdb.d/`,
por lo que PostgreSQL ejecuta automáticamente al arrancar (solo la primera vez
que se crea el volumen):

- Conecta a la base de datos `rag`
- Crea la extensión `pgvector` (`CREATE EXTENSION IF NOT EXISTS vector`)

Cuando la app arranca, `db.init_db()` crea las tablas `chunks`, `cache` y
`sessions` si aún no existen.

# 4. Para parar y borrar contenedores (mantiene el volumen de BD)
docker compose down

# Borrar también el volumen de PostgreSQL (¡pierdes los datos indexados!)
docker compose down -v
```

Servidor MCP (stdio) dentro del contenedor:

```bash
docker compose run --rm app python -m rag_agent_tool.server
```

Ingesta de documentos colocados en `./data/sources` (montados en el contenedor):

```bash
docker compose exec app python -m rag_agent_tool.ingestion.ingest
docker compose exec app python -m rag_agent_tool.ingestion.ingest --reingest
```

### Variables de entorno clave en `.env`

| Variable | Valor por defecto en compose | Descripción |
|---|---|---|
| `RAG_DATABASE_URL` | `postgresql+psycopg://postgres:postgres@db:5432/rag` | URL de PostgreSQL |
| `RAG_LLM_API_KEY` | (vacío) | API key del LLM / embeddings |
| `RAG_EMBEDDING_API_KEY` | (vacío) | API key de embeddings |
| `RAG_ALLOW_WEB` | `false` | Permitir indexar URLs |
| `RAG_ALLOW_SCRAPING` | `false` | Permitir crawling web |
| `RAG_LOG_LEVEL` | `INFO` | Nivel de logs |

Las variables que no definas en `.env` toman el valor por defecto del `Dockerfile`.

## Ingesta

Coloca los archivos en `RAG_SOURCES_DIR` (`data/sources` por defecto) y ejecuta:

```bash
python -m rag_agent_tool.ingestion.ingest
```

También puedes indexar una fuente concreta o reindexar todo:

```bash
python -m rag_agent_tool.ingestion.ingest data/sources/manual.pdf
python -m rag_agent_tool.ingestion.ingest --reingest
```

O usar la API:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "manual.pdf"}'

curl -X POST http://localhost:8000/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "max_depth": 1, "ingest": true}'
```

Formatos: PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML y URLs. Las URLs requieren
`RAG_ALLOW_WEB=true`; el crawling requiere `RAG_ALLOW_SCRAPING=true`. Detalle en
[`docs/ingestion.md`](docs/ingestion.md).

## Tools MCP

| Tool | Parámetros | Retorno |
|---|---|---|
| `rag_retrieve` | `query`, `top_k?`, `source?` | chunks + scores |
| `rag_rerank` | `query`, `top_k?`, `source?` | chunks reordenados |
| `rag_answer` | `question`, `top_k?`, `source?`, `session_id?` | respuesta + fuentes + metadatos |
| `rag_converse` | `question`, `top_k?`, `source?`, `history?`, `session_id?` | respuesta agéntica multi-turno |
| `rag_reingest` | `source?` | resultado de reindexado |
| `rag_scrape` | `url`, `max_depth?`, `max_pages?`, `save?`, `ingest?` | páginas rastreadas + ingestadas |
| `rag_status` | - | estado del sistema |

Detalle del contrato: [`docs/agent.md`](docs/agent.md). Variables:
[`docs/configuration.md`](docs/configuration.md).

## Observabilidad

- Logs estructurados en JSON por defecto (estándar para MCP stdio, escritos por **stderr**).
- `request-id` correlacionado mediante `contextvars`; echo de cabecera `X-Request-ID`.
- Métricas Prometheus en `/metrics` (formato `text/plain; version=0.0.4`): counters e histogramas de HTTP, retrieval, generation, LLM, embeddings, ingestion, tools, operaciones y errores.
- Métricas de negocio adicionales: `rag_llm_tokens_total`, `rag_llm_estimated_cost_usd_total`, `rag_circuit_breaker_state_total`, `rag_degraded_responses_total`, `rag_cache_hits_total`, `rag_cache_misses_total`.

## Tests

```bash
python -m pytest
```

> Los tests no requieren PostgreSQL ni API key: mockean recuperación/generación,
> embeddings, sesiones de BD y HTTP, y comprueban el contrato MCP, la paridad con
> REST, los loaders, la idempotencia y el crawling.

## Notas de compatibilidad

- Requiere `mcp>=2`. En v2 `FastMCP` se llama `MCPServer`; el módulo `rag_agent_tool/server.py` usa `MCPServer` manteniendo el mismo rol.
- Los logs se escriben por **stderr** para no contaminar el canal stdio de MCP.
- `rag_status` devuelve `degraded` si PostgreSQL no está accesible; el resto de tools devuelven el error correspondiente.
- Los nombres `RAG_SCRAPE_MAX_*` y `RAG_SCRAPE_DIR` siguen aceptándose como alias de `RAG_SCRAPING_MAX_*` y `RAG_SCRAPING_DIR`.
