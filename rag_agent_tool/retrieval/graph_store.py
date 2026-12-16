"""Construcci\u00f3n del grafo de conocimiento con SimpleKGPipeline sobre Neo4j.

Carga los documentos de ``data/sources`` (PDF, texto, DOCX), extrae entidades y
relaciones mediante un LLM, genera embeddings y escribe el grafo en Neo4j.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from config.settings import get_settings
from rag_agent_tool.observability.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Esquema / ontolog\u00eda ligera
# ---------------------------------------------------------------------------

SCHEMA: dict[str, Any] = {
    "node_types": [
        "Documento",
        "Procedimiento",
        "Sistema",
        "T\u00e9cnica",
        "Herramienta",
    ],
    "relationship_types": [
        "CONTIENE",
        "MENCIONA",
        "USA",
        "DEPENDE_DE",
        "APLICA",
    ],
    "patterns": [
        ("Documento", "CONTIENE", "Procedimiento"),
        ("Documento", "MENCIONA", "Sistema"),
        ("Documento", "MENCIONA", "T\u00e9cnica"),
        ("Documento", "MENCIONA", "Herramienta"),
        ("Procedimiento", "USA", "Herramienta"),
        ("Procedimiento", "DEPENDE_DE", "Sistema"),
        ("Procedimiento", "APLICA", "T\u00e9cnica"),
    ],
}

# ---------------------------------------------------------------------------
# Factory de driver y pipeline
# ---------------------------------------------------------------------------


def get_neo4j_driver() -> GraphDatabase._Driver:  # type: ignore[misc]
    """Conexi\u00f3n singleton a Neo4j."""
    settings = get_settings()
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


def build_kg_pipeline(driver: GraphDatabase._Driver | None = None):  # type: ignore[misc]
    """Construye y devuelve un SimpleKGPipeline configurado.

    Reutiliza los mismos clientes OpenAI-compatible (chat + embeddings) que el
    resto del sistema RAG, respetando RAG_LLM_API_KEY / RAG_LLM_BASE_URL y
    RAG_EMBEDDING_API_KEY / RAG_EMBEDDING_BASE_URL para proveedores no-OpenAI
    (Ollama, OpenRouter, Groq, Azure, etc.).
    """
    settings = get_settings()
    driver = driver or get_neo4j_driver()

    from neo4j_graphrag.embeddings import OpenAIEmbeddings
    from neo4j_graphrag.llm import OpenAILLM

    llm_kwargs: dict[str, Any] = {"model_name": settings.llm_model}
    if settings.llm_api_key:
        llm_kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url:
        llm_kwargs["base_url"] = settings.llm_base_url

    embedder_kwargs: dict[str, Any] = {"model": settings.embedding_model}
    if settings.embedding_api_key:
        embedder_kwargs["api_key"] = settings.embedding_api_key
    if settings.embedding_base_url:
        embedder_kwargs["base_url"] = settings.embedding_base_url

    llm = OpenAILLM(**llm_kwargs)
    embedder = OpenAIEmbeddings(**embedder_kwargs)

    from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline

    kg = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        schema=SCHEMA,
        from_file=True,
        on_error="IGNORE",
        perform_entity_resolution=True,
    )

    return kg


# ---------------------------------------------------------------------------
# Funciones p\u00fablicas
# ---------------------------------------------------------------------------


async def build_graph_from_sources(
    sources_dir: str | None = None,
) -> dict[str, Any]:
    """Construye (o actualiza) el grafo de conocimiento desde los fuentes.

    Args:
        sources_dir: Directorio con los documentos; usa RAG_SOURCES_DIR si es ``None``.

    Returns:
        Diccionario con estad\u00edsticas del grafo resultante.
    """
    settings = get_settings()
    driver = get_neo4j_driver()
    kg = build_kg_pipeline(driver)

    src = Path(sources_dir or settings.sources_dir)
    files = [f for f in src.rglob("*") if f.is_file()]
    file_count = len(files)

    logger.info("Building knowledge graph from %d files in %s", file_count, src)

    try:
        for file_path in files:
            await kg.run_async(file_path=str(file_path))  # type: ignore[call-arg]
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error building KG")
        driver.close()
        return {"status": "error", "error": str(exc)}

    try:
        nodes = driver.execute_query("MATCH (n) RETURN count(n) AS nodes", database_="neo4j")
        rels = driver.execute_query(
            "MATCH ()-[r]->() RETURN count(r) AS relationships", database_="neo4j"
        )

        stats: dict[str, Any] = {
            "status": "ok",
            "files_processed": file_count,
            "nodes": int(nodes.records[0].get("nodes", 0)),
            "relationships": int(rels.records[0].get("relationships", 0)),
        }
    except Exception as exc:  # noqa: BLE001
        stats = {"status": "ok_partial", "files_processed": file_count, "error": str(exc)}
    finally:
        driver.close()

    return stats


async def graph_health() -> dict[str, Any]:
    """Verifica la conexi\u00f3n con Neo4j y devuelve el estado del grafo."""
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        result = driver.execute_query("RETURN 1 AS ping", database_="neo4j")
        connected = bool(result.records[0].get("ping"))

        nodes_r = driver.execute_query("MATCH (n) RETURN count(n) AS cnt", database_="neo4j")
        rels_r = driver.execute_query("MATCH ()-[r]->() RETURN count(r) AS cnt", database_="neo4j")

        return {
            "connected": connected,
            "uri": settings.neo4j_uri,
            "nodes": int(nodes_r.records[0].get("cnt", 0)),
            "relationships": int(rels_r.records[0].get("cnt", 0)),
        }
    except Exception as exc:  # noqa: BLE001
        return {"connected": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        driver.close()
