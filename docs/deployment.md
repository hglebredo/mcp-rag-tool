# Despliegue con Docker

El proyecto incluye un `Dockerfile` único (base `python:3.12-slim`) y un
`docker-compose.yml` que orquesta PostgreSQL/pgvector y las capas por
comando.

**Código:** `docker-compose.yml`, `api/app.py::lifespan`, `db/session.py::init_db`.

## Puertos

| Servicio | Puerto host | Comentario |
|---|---|---|
| `pgvector` | 5432 | PostgreSQL + pgvector |
| `neo4j` | 7687 / 7474 | Grafo de conocimiento (Bolt / Browser) |
| `rag-api` | 8000 | API REST (FastAPI/uvicorn) |

Servicios: `pgvector`, `neo4j`, `rag-api`, `rag-agent`, `rag-retrieval`,
`rag-ingest`, `rag-generation`.

## Pasos

1. Copiar `.env.example` a `.env` y ajustar API keys y proveedores:

   ```bash
   cp .env.example .env
   ```

2. Ejecutar el stack:

   ```bash
   docker compose up --build
   ```

3. La ingesta (capa `rag-ingest`) y la consulta:

   ```bash
   docker compose exec rag-ingest python -m rag_agent_tool.ingestion.ingest
   curl http://localhost:8000/tools
   ```

## Configuración de la base de datos

Los servicios usan `.env` (`env_file`) y `RAG_DATABASE_URL`
(`postgresql+psycopg://rag:rag@pgvector:5432/rag`). El servicio `pgvector`
crea el usuario `rag`, la contraseña `rag` y la base de datos `rag`.

## Variables

Todas las variables se configuran en `.env` (ver
[`configuration.md`](configuration.md)).

## Migraciones

**Código:** `db/session.py::init_db`, `api/app.py::lifespan`.

Al levantar el stack, el lifespan de la API (`api/app.py`) ejecuta
`db.init_db()`, que crea la extensión `pgvector` y las tablas base
(`chunks`, `cache`, `sessions`) si no existen.

El script `python -m scripts.migrate` es idempotente y no toca datos
existentes; aplica además la tabla de evaluación `rag_eval_runs` y el
índice sobre `CacheEntry.expires_at` (TTL). Ejecutarlo explícitamente
cuando se necesite la tabla de evaluación o el índice de TTL:

```bash
python -m scripts.migrate
```
