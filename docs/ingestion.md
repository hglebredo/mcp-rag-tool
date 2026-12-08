# Ingesta multi-formato

Convierte fuentes heterogéneas en chunks indexados en PostgreSQL + pgvector.

## Pipeline

```
fuente
  - loaders.py        extrae texto (PDF, DOCX, TXT/MD, CSV, XLSX/XLS, HTML, URL)
  - preprocessing.py  normaliza espacios, saltos de línea y caracteres de control
  - chunking.py       trocea con RAG_CHUNK_SIZE / RAG_CHUNK_OVERLAP
  - dedup.py          elimina chunks vacíos o repetidos
  - embeddings.py     genera embeddings por lotes (RAG_EMBEDDING_BATCH_SIZE)
  - ingest.py         reemplaza los chunks de la fuente e invalida la caché
```

La reindexación es idempotente: antes de insertar se borran los chunks previos de
`(collection, source)`. Cada ingesta vacía la tabla `cache` para no servir
respuestas construidas con fragmentos obsoletos.

**Código:** `rag_agent_tool/ingestion/loaders.py::load_source`, `rag_agent_tool/ingestion/preprocessing.py::preprocess_text`, `rag_agent_tool/ingestion/chunking.py::chunk_text`, `rag_agent_tool/ingestion/dedup.py::dedup_chunks`, `rag_agent_tool/ingestion/embeddings.py::embed_chunks`, `rag_agent_tool/ingestion/ingest.py::ingest`.

## Formatos

| Formato | Extensiones | Implementación |
|---|---|---|
| PDF | `.pdf` | `pypdf` (`PyPDF2` como fallback) |
| Word | `.docx` | `python-docx` (párrafos y tablas) |
| Texto | `.txt`, `.md`, `.markdown` | UTF-8 (`utf-8-sig`) |
| CSV | `.csv` | `pandas` (UTF-8 y fallback latin-1) |
| Excel | `.xlsx`, `.xls` | `pandas` + `openpyxl` / `xlrd` |
| HTML | `.html`, `.htm` | BeautifulSoup + `lxml` (fallback `html.parser`) |
| URL | `http(s)` | `httpx`; PDF y HTML detectados por `Content-Type` |

El texto se guarda como filas separadas por ` | ` en CSV/Excel, con una cabecera
`# Sheet: <nombre>` por hoja. De los documentos DOCX se extraen también las tablas.

## Fuentes

Una fuente puede ser:

- una URL `http(s)` (requiere `RAG_ALLOW_WEB=true`);
- una ruta absoluta o relativa al directorio de trabajo;
- un nombre relativo a `RAG_SOURCES_DIR` (por defecto `data/sources`);
- un directorio, que se recorre recursivamente buscando extensiones soportadas.

## CLI

**Código:** `rag_agent_tool/ingestion/ingest.py::main`.

```bash
# Indexa todos los archivos de RAG_SOURCES_DIR
python -m rag_agent_tool.ingestion.ingest

# Indexa una fuente concreta
python -m rag_agent_tool.ingestion.ingest data/sources/manual.pdf
python -m rag_agent_tool.ingestion.ingest https://example.com/doc

# Reindexa todas las fuentes ya almacenadas
python -m rag_agent_tool.ingestion.ingest --reingest
```

La salida es JSON con `source`, `collection`, `format`, `chunks` y `status`
(`ok`, `empty` o `partial`). En modo directorio los errores de una fuente se
acumulan en `errors` sin abortar el resto del lote.

Cada operación de ingesta se instrumenta con las métricas `rag_ingests_total`
(`status: ok|empty|error`) y `rag_ingest_duration_seconds`.

## API REST

**Código:** `api/app.py::ingest_source`, `api/app.py::scrape_url`.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "manual.pdf"}'

curl -X POST http://localhost:8000/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "max_depth": 1, "max_pages": 10, "ingest": true}'
```

Errores: `404` fuente inexistente, `403` capacidad deshabilitada
(`RAG_ALLOW_WEB` / `RAG_ALLOW_SCRAPING`), `422` parámetros o fuente inválidos.

## Tools MCP

**Código:** `rag_agent_tool/agent/tools.py::rag_reingest`, `rag_agent_tool/agent/tools.py::rag_scrape`.

- `rag_reingest(source?)`: reindexa una fuente o todas las almacenadas. Sin fuente,
  si la colección está vacía intenta indexar `RAG_SOURCES_DIR`.
- `rag_scrape(url, max_depth?, max_pages?, save?, ingest?)`: crawling BFS del mismo
  dominio; requiere `RAG_ALLOW_SCRAPING=true`.

## Scraping BFS

**Código:** `rag_agent_tool/ingestion/scraping/crawler.py::iter_pages`, `rag_agent_tool/ingestion/scrape.py::scrape`.

`ingestion/scraping/crawler.py` recorre en anchura desde la URL semilla, limita la
profundidad y el número de páginas y descarta enlaces de otros dominios. Por cada
página:

- `save=true` escribe el texto en `RAG_SCRAPING_DIR` (`page-1.txt`, `page-2.txt`, ...);
- `ingest=true` la indexa con `source=<url>` y `format=url`.

El timeout por página es `RAG_SCRAPING_TIMEOUT` y el User-Agent
`RAG_SCRAPING_USER_AGENT`.

## Configuración

**Código:** `config/settings.py::Settings`.

| Variable | Uso |
|---|---|
| `RAG_SOURCES_DIR` | directorio de fuentes para ingesta masiva |
| `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | troceado |
| `RAG_EMBEDDING_BATCH_SIZE` | textos por llamada de embeddings |
| `RAG_ALLOW_WEB` | habilita URLs |
| `RAG_ALLOW_SCRAPING` | habilita crawling |
| `RAG_SCRAPING_MAX_DEPTH`, `RAG_SCRAPING_MAX_PAGES` | límites del BFS |
| `RAG_SCRAPING_TIMEOUT` | timeout HTTP por página |
| `RAG_SCRAPING_DIR` | destino de `save=true` |
| `RAG_SCRAPING_USER_AGENT` | User-Agent de scraping y URLs |

Detalle completo en [`configuration.md`](configuration.md).

## Chunking semántico

**Código:** `rag_agent_tool/ingestion/semantic_chunking.py::semantic_chunk_text`.

`ingestion/semantic_chunking.py` ofrece `semantic_chunk_text(...)`. Sin embedder
delega en el chunking determinista; con un embedder corta en las fronteras donde
cae la similitud entre frases (umbral adaptativo = mediana de similitudes
adyacentes). La ingesta base usa `chunking.py` para no añadir llamadas al LLM.
