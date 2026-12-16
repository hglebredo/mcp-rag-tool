# =====================================================================
# MCP RAG Tool — Docker multistage
# =====================================================================
# Etapa 1: builder — instala dependencias en un venv aislado
# =====================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv /opt/venv

# Dependientes del sistema para compilar algunas ruedas (psycopg, lxml, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        libxml2-dev \
        libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# =====================================================================
# Etapa 2: runtime — solo el venv + código de la app, usuario no-root
# =====================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    MCP_TRANSPORT=stdio

# libpq solo para runtime de psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 appuser \
    && useradd -u 1000 -g appuser -m -s /bin/bash appuser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

# Código de la aplicación
COPY --chown=appuser:appuser . .

USER appuser

# Puerto de la API REST
EXPOSE 8000

# Variables con valores por defecto razonables para contenedor
ENV RAG_DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5432/rag \
    NEO4J_URI=bolt://localhost:7687 \
    RAG_SOURCES_DIR=/app/data/sources \
    RAG_ALLOW_WEB=false \
    RAG_ALLOW_SCRAPING=false \
    RAG_LOG_FORMAT=json \
    RAG_LOG_LEVEL=INFO

# Entrypoint: inicia la API REST. Para el servidor MCP por stdio usa
#   docker compose run --rm rag-api python -m rag_agent_tool.server
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
