# MCP RAG Tool

[![CI](https://github.com/hglebredo/mcp-rag-tool/actions/workflows/ci.yml/badge.svg)](https://github.com/hglebredo/mcp-rag-tool/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![RAG](https://img.shields.io/badge/RAG-pgvector%20%2B%20Neo4j%20GraphRAG-green)
![MCP](https://img.shields.io/badge/MCP-10%20tools-orange)

**RAG-as-a-Service sobre cualquier corpus documental** — un servidor MCP + API REST que responde preguntas fundamentadas en tus documentos (con citas, sin alucinaciones), sobre búsqueda vectorial y un grafo de conocimiento, pensado para producción: observabilidad, resiliencia, evaluación y HITL incluidos.

🇬🇧 [English README](README.md)

```text
                        ┌─────────────────────────────────────────────┐
 Agentes (MCP stdio) ──▶ │              MCP RAG Tool                   │ ◀── Clientes REST (HTTP)
                        │                                             │
                        │  10 tools: rag_* (RAG vectorial) + graph_*  │
                        │  bucle agéntico: retrieve → grade → rewrite │
                        │  HITL aprobar / rechazar / editar           │
                        └──────┬──────────────┬──────────────┬────────┘
                               │              │              │
                    ┌──────────▼───┐   ┌──────▼──────┐  ┌────▼─────────┐
                    │  PostgreSQL  │   │    Neo4j    │  │ Observabilidad│
                    │  + pgvector  │   │  GraphRAG   │  │ Prometheus,  │
                    │  chunks+caché│   │ Text2Cypher │  │ logs JSON,   │
                    └──────────▲───┘   └──────▲──────┘  │ coste LLM $  │
                               │              │         └──────────────┘
                    ┌──────────┴──────────────┴────────┐
                    │ Ingesta: PDF/DOCX/MD/CSV/XLSX/   │
                    │ HTML/URLs → chunking, dedup,     │
                    │ embeddings, re-ingesta idempotente│
                    └──────────────────────────────────┘
```

## Descripción general

La herramienta `mcp-rag-tool` es un servidor MCP (Model Context Protocol) con API REST integrada que implementa un pipeline RAG completo sobre _PostgreSQL/pgvector_ y un grafo de conocimiento en _Neo4j_. 

El sistema expone diez herramientas: las siete RAG vectorial (`rag_retrieve`, `rag_rerank`, `rag_answer`, `rag_converse`, `rag_reingest`, `rag_scrape` y `rag_status`) y tres GraphRAG sobre Neo4j (`graph_retrieve`, `graph_answer`, `graph_converse`). Las tools RAG recuperan fragmentos semánticos por similitud vectorial en pgvector; las tools GraphRAG consultan el grafo de conocimiento con relaciones tipadas entre entidades, combinando VectorRetriever (similitud sobre nodos del grafo) y Text2Cypher (traducción de pregunta a Cypher). El pipeline de ingesta cubre la carga, preprocesamiento, deduplicación, chunking con solapamiento, generación de embeddings y persistencia; el bucle agéntico opcional implementa un _ciclo retrieve_ → _grade_ → _rewrite con límite configurable_ y soporte para _human-in-the-loop (HITL)_.

## Inicio rápido

```bash
copy .env.example .env    # configura claves LLM + embeddings (OpenAI-compatible)
docker compose up --build # pgvector + neo4j + rag-api (puerto 8000)
curl -X POST http://localhost:8000/answer -H "Content-Type: application/json" \
  -d "{\"question\": \"¿Qué dice la documentación sobre X?\"}"
```

## Capabilidades disponibles en este momento

**Código:** `rag_agent_tool/server.py::create_server`, `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/agent/agentic.py::rag_answer_agentic`, `rag_agent_tool/ingestion/ingest.py::ingest`.

- Servidor MCP vía SDK de Python (`MCPServer`, antiguo `FastMCP`) en `rag_agent_tool/server.py`.
- Contrato único de tools, con firmas tipadas, docstrings y `@track_tool`.
- Recuperación semántica con pgvector, respuesta determinista con citas y modo agéntico básico.
- Ingesta multi-formato: PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML y URLs.
- Preprocesado, deduplicación, chunking con solapamiento (y chunking semántico opcional).
- Scraping BFS con límites de profundidad/páginas, guardado e indexado.
- Ingesta idempotente: reemplaza chunks y limpia la caché.
- API REST con `POST /ingest`, `POST /scrape`, `GET /tools`, `GET /status`,
  `GET /health`, `GET /metrics`, `GET /sources`, `GET /cache/stats`,
  `GET /sessions`, `DELETE /cache` (purga), `POST /evaluate`, `POST /retrieve`, `POST /answer`,
  `POST /answer/resume` y `POST /tools/{name}/invoke`.
- Reintentos con backoff ante errores transitorios (429/5xx/timeouts) en
  llamadas al LLM y de embeddings, con configuración
  `RAG_LLM_MAX_RETRIES`, `RAG_LLM_TIMEOUT_SECONDS` y
  `RAG_EMBEDDING_TIMEOUT_SECONDS`.
- Tests de contrato, MCP, ingesta, evaluación, observabilidad, resiliencia
  y de los casos de uso.
- Despliegue con Docker: `Dockerfile` (`python:3.12-slim`) y
  `docker-compose.yml` con `pgvector` (5432), `neo4j` (7687/7474) y
  `rag-api` (puerto 8000); el servicio `rag-api` ejecuta la API REST y el
  código MCP desde la imagen única usando `env_file: .env`, con
  `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag` y
  `NEO4J_URI=bolt://neo4j:7687`.
- Configuración sin valores hardcodeados: toda la configuración
  lee desde `.env` / `.env.example` con prefijo `RAG_*`
  (`env_prefix="RAG_"` en `config/settings.py`).
- **API key para protección de endpoints**: se lee la variable de entorno
  `RAG_API_KEY` (definida en `.env` o el entorno). Si está definida, los
  endpoints de la API REST requieren `Authorization: Bearer <key>`. Las rutas
  públicas son `/health`, `/`, `/docs`, `/metrics`. Dejarla vacía en
  `.env.example` mantiene la API abierta para desarrollo local.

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
├── retrieval/           retrieve, rerank (pgvector), graph_store (Neo4j/SimpleKGPipeline), graph_retrieve (GraphRAG)
├── generation/        prompt determinista, generator con citas
├── agent/             tools.py (contrato), agentic.py (bucle retrieve → grade → rewrite)
├── observability/     logs JSON, request-id, métricas Prometheus (FEATURE)
│   └── metrics.py         métricas de negocio, track_llm_call, record_*
├── utils/             reintentos con backoff, cliente OpenAI-compatible, circuit breaker
├── evaluation/        métricas RAG (LLM-as-judge), store (FEATURE)
└── security/          (reservado para auth/rate limit)
api/app.py             FastAPI
Dockerfile              imagen única (python:3.12-slim)
docker-compose.yml      pgvector + neo4j + rag-api
tests/                 pytest (sin credenciales)
```

## Arranque local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # usar localhost fuera de Docker, ajustar API key, etc.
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

**Código:** `docker-compose.yml`, `api/app.py::lifespan`, `db/session.py::init_db`.

> La Base de Datos PostgreSQL con pgvector se despliega en contenedor automáticamente.

```bash
docker compose up --build
```

Servicios del stack: `pgvector` (PostgreSQL + pgvector en el puerto 5432),
`neo4j` (grafo de conocimiento en los puertos 7687/7474) y `rag-api`
(API REST en el puerto 8000), construidos desde el `Dockerfile` único
(`python:3.12-slim`). El servicio `rag-api` usa `.env` (`env_file`) y Compose
sobrescribe `RAG_DATABASE_URL=postgresql+psycopg://rag:rag@pgvector:5432/rag`
y `NEO4J_URI=bolt://neo4j:7687` para apuntar a los servicios de Compose.

Detalle en [`docs/deployment.md`](docs/deployment.md).

## Ingesta

**Código:** `rag_agent_tool/ingestion/ingest.py::ingest`, `rag_agent_tool/ingestion/ingest.py::reingest`, `rag_agent_tool/ingestion/scrape.py::scrape`, `api/app.py::ingest_source`.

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

**Código:** `rag_agent_tool/agent/tools.py::rag_retrieve`, `rag_agent_tool/agent/tools.py::rag_converse`, `rag_agent_tool/agent/tools.py::rag_status`.

| Tool | Parámetros | Retorno |
|---|---|---|
| `rag_retrieve` | `query`, `top_k?`, `source?` | chunks + scores (pgvector) |
| `rag_rerank` | `query`, `top_k?`, `source?` | chunks reordenados |
| `rag_answer` | `question`, `top_k?`, `source?`, `session_id?` | respuesta + fuentes + metadatos |
| `rag_converse` | `question`, `top_k?`, `source?`, `history?`, `session_id?` | respuesta agéntica multi-turno |
| `rag_reingest` | `source?` | resultado de reindexado |
| `rag_scrape` | `url`, `max_depth?`, `max_pages?`, `save?`, `ingest?` | páginas rastreadas + ingestadas |
| `rag_status` | - | estado del sistema (pgvector) |
| `graph_retrieve` | `query`, `top_k?`, `method?` | entidades y relaciones del grafo Neo4j |
| `graph_answer` | `question`, `top_k?`, `method?` | respuesta fundamentada en el grafo |
| `graph_converse` | `question`, `top_k?`, `method?`, `history?` | conversación agéntica sobre el grafo |

Detalle del contrato: [`docs/agent.md`](docs/agent.md). Variables:
[`docs/configuration.md`](docs/configuration.md).

## GraphRAG - Grafo de conocimiento con Neo4j

**Código:** `rag_agent_tool/retrieval/graph_store.py`, `rag_agent_tool/retrieval/graph_retrieve.py`.

Además del RAG vectorial sobre pgvector, el sistema mantiene un grafo de conocimiento en Neo4j construido con `SimpleKGPipeline` (de `neo4j-graphrag`). El grafo captura relaciones tipadas entre entidades que la búsqueda por similitud no recupera:

- **Construcción:** los documentos de `data/sources` se cargan, trocean y procesan con un LLM para extraer nodos (`Documento`, `Procedimiento`, `Sistema`, `Técnica`, `Herramienta`) y relaciones (`CONTIENE`, `MENCIÓNA`, `USA`, `DEPENDE_DE`, `APLICA`). `SimpleKGPipeline` genera embeddings, resuelve entidades duplicadas y escribe el grafo.
- **Consulta:** las tres tools GraphRAG combinan tres estrategias:
  - `VectorRetriever`: similitud vectorial sobre nodos del grafo.
  - `Text2Cypher`: traduce la pregunta a Cypher y ejecuta directamente en Neo4j.
  - Híbrido: ambos métodos combinados con el LLM para generar respuestas fundamentadas.

```bash
# Levantar Neo4j junto con PostgreSQL
docker compose up --build -d

# Construir/actualizar el grafo desde los documentos
python -c "from rag_agent_tool.retrieval.graph_store import build_graph_from_sources; import asyncio; print(asyncio.run(build_graph_from_sources()))"

# Consultar por vector (similitud semántica en Neo4j)
graph_retrieve query="forensic analysis" method=vector

# Traducir pregunta a Cypher y ejecutar
graph_retrieve query="qué herramientas usa el procedimiento X?" method=text2cypher

# Híbrido: ambos combinados
graph_retrieve query="análisis forense Python" method=hybrid

# Responder con GraphRAG (retriever + LLM)
graph_answer question="¿Cómo se realiza el análisis forense de memoria?"
```

Configuración Neo4j en `.env`: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.

## Observabilidad

**Código:** `rag_agent_tool/observability/metrics.py::render_metrics`, `rag_agent_tool/observability/metrics.py::track_tool`.

- Logs estructurados en JSON por defecto (estándar para MCP stdio, escritos por **stderr**).
- `request-id` correlacionado mediante `contextvars`; echo de cabecera `X-Request-ID`.
- Métricas Prometheus en `/metrics` (formato `text/plain; version=0.0.4`): counters e histogramas de HTTP, retrieval, generation, LLM, embeddings, ingestion, tools, operaciones y errores.
- Métricas de negocio adicionales: `rag_llm_tokens_total`, `rag_llm_estimated_cost_usd_total`, `rag_circuit_breaker_state_total`, `rag_degraded_responses_total`, `rag_cache_hits_total`, `rag_cache_misses_total`.

## Tests

**Código:** `tests/fakes.py`, `tests/conftest.py`.

```bash
python -m pytest
```

Los tests no requieren PostgreSQL ni API key: mockean recuperación/generación,
embeddings, sesiones de BD y HTTP, y comprueban el contrato MCP, la paridad con
REST, los loaders, la idempotencia y el crawling.

## Notas de compatibilidad

**Código:** `rag_agent_tool/server.py::create_server`, `rag_agent_tool/agent/tools.py::rag_status`.

- Requiere `mcp>=2`. En v2 `FastMCP` se llama `MCPServer`; el módulo   `rag_agent_tool/server.py` 
  usa `MCPServer` manteniendo el mismo rol.
- Los logs se escriben por **stderr** para no contaminar el canal stdio de MCP.
- `rag_status` devuelve `degraded` si PostgreSQL no está accesible; el resto de tools devuelven el error correspondiente.
- Los nombres `RAG_SCRAPE_MAX_*` y `RAG_SCRAPE_DIR` siguen aceptándose como alias de `RAG_SCRAPING_MAX_*` y `RAG_SCRAPING_DIR`.

### Control de tokens del contexto de generación

**Código:** `rag_agent_tool/generation/prompt.py::_fit_chunks_to_tokens`, `rag_agent_tool/utils/tokens.py::count_tokens`.

`RAG_MAX_CONTEXT_TOKENS` (por defecto `3000`) limita el total de tokens del
contexto enviado al LLM (chunks recuperados + pregunta + prompt de sistema).
Si el contexto recuperado excede el presupuesto:

1. Se eliminan chunks del final (menos relevantes) hasta entrar en el límite.
2. Si aún así no cabe, se trunca el último chunk que entra.

Además, el prompt de sistema instruye al modelo a responder de forma **extremadamente
concisa y directa**, usando la menor cantidad de tokens posible (sin relleno ni
despedidas). Esto evita que respuestas largas consuman tokens de salida
innecesariamente.

## Logging estructurado y asíncrono

El proyecto usa `logging` de la librería estándar con formateo **JSON por línea** (por defecto) y, opcionalmente, un modo **asíncrono** basado en `QueueHandler` + `QueueListener` (patrón del Logging Cookbook de Python).

### ¿Por qué asíncrono?

Los handlers de archivo o red pueden bloquear (I/O, DNS, etc.). En un servidor FastAPI asyncio o MCP stdio, eso congelaría el event loop o el canal stdio. Con el modo asíncrono:

1. `QueueHandler` escribe el registro en una cola en memoria (rápido, no bloquea).
2. Un `QueueListener` ejecuta en un hilo dedicado sus handlers (archivo rotado, stderr).

### Activar modo asíncrono

En `.env`:

```env
RAG_LOG_ASYNC=true
RAG_LOG_FILE=logs/rag.log
RAG_LOG_MAX_BYTES=10485760
RAG_LOG_BACKUP_COUNT=5
```

Si `RAG_LOG_ASYNC=true` y se indica `RAG_LOG_FILE`, los registros van a un archivo rotado (10 MB por defecto, 5 copias) y a `stderr` (nivel configurado por `RAG_LOG_LEVEL`). Si no se indica archivo, solo se escribe a `stderr`.

### Contexto correlacionado

Cada registro incluye:

- `request_id` - id de la request actual (vía `contextvars`, propagado entre hilos y asyncio).
- `operation`, `component` - operación y componente de negocio (inyectables con `set_operation` / `set_component`).
- `user`, `ip` - usuario y IP del cliente (inyectables con `set_user` / `set_ip`).

Ejemplo de uso en código:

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
    logger.info("Iniciando ingesta", extra={"source": "manual.pdf"})
finally:
    reset_request_id(rid)
    reset_operation(op)
    reset_user(None)
    reset_ip(None)
```

Los logs se escriben siempre por **stderr** para no contaminar el canal stdio de MCP.

### Endpoint `GET /logs`

Consulta las últimas líneas del archivo de log desde la API:

```bash
# Últimas 100 líneas (por defecto)
curl http://localhost:8000/logs

# Últimas 50 líneas
curl "http://localhost:8000/logs?lines=50"
```

Respuesta ejemplo:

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

Si `RAG_LOG_FILE` no está definido o el archivo no existe, devuelve `{"file": null, "lines": [], "count": 0}`.
