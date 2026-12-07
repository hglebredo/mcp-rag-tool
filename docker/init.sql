-- docker/init.sql
-- Ejecutado automáticamente por PostgreSQL la primera vez que se inicializa
-- el volumen de datos (directorio /docker-entrypoint-initdb.d).

-- Conectarse a la base de datos 'rag' (creada por POSTGRES_DB)
\c rag

-- Extensión pgvector para búsqueda de semejanza vectorial
CREATE EXTENSION IF NOT EXISTS vector;

COMMENT ON EXTENSION vector IS 'pgvector para búsqueda de semejanza en RAG';
