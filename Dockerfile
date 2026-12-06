# Dockerfile único (multi-capa): imagen base python:3.12-slim, reutilizada
# por los servicios rag-api, rag-agent, rag-retrieval, rag-ingest y
# rag-generation definidos en docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Puerto del contrato REST (rag-api: uvicorn api.app:app --port 8000).
EXPOSE 8000

# Comando por defecto: API REST. Los demás servicios sobrescriben el
# comando en docker-compose.yml.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]