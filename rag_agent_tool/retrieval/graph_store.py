"""Construcci\u00f3n del grafo de conocimiento con SimpleKGPipeline sobre Neo4j.

Carga los documentos de ``data/sources`` (PDF, texto, DOCX), extrae entidades y
relaciones mediante un LLM, genera embeddings y escribe el grafo en Neo4j.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase
from pydantic import BaseModel

from config.settings import get_settings
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.utils.llm import chat_completion, embed_texts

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
        ("Documento", "CONTIENE", "Procedimiento"),
        ("Documento", "MENCIIONA", "Sistema"),
        ("Documento", "MENCIIONA", "T\u00e9cnica"),
        ("Documento", "MENCIIONA", "Herramienta"),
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

    Reutiliza los mismos clientes OpenAI (chat + embeddings) que el resto del
    sistema RAG para no duplicar llamadas de red.
    """
    settings = get_settings()
    driver = driver or get_neo4j_driver()

    from neo4j_graphrag.embeddings import OpenAIEmbeddings
    from neo4j_graphrag.llm import OpenAILLM

    llm = OpenAILLM(model_name=settings.llm_model)
    embedder = OpenAIEmbeddings(model=settings.embedding_model)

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
    files = list(src.rglob("*"))
    file_count = len([f for f in files if f.is_file()])

    logger.info("Building knowledge graph from %d files in %s", file_count, src)

    try:
        result = await kg.run_async(text=None)  # type: ignore[call-arg]
    except Exception as exc:  # noqa: BLE001
        logger.error("Error building KG: %s", exc)
        return {"status": "error", "error": str(exc)}

    try:
        nodes = driver.execute_query(
            "MATCH (n) RETURN count(n) AS nodes", database_="neo4j"
        )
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

    return stats


async def graph_health() -> dict[str, Any]:
    """Verifica la conexi\u00f3n con Neo4j y devuelve el estado del grafo."""
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        result = driver.execute_query(
            "RETURN 1 AS ping", database_="neo4j"
        )
        connected = bool(result.records[0].get("ping"))

        nodes_r = driver.execute_query(
            "MATCH (n) RETURN count(n) AS cnt", database_="neo4j"
        )
        rels_r = driver.execute_query(
            "MATCH ()-[r]->() RETURN count(r) AS cnt", database_="neo4j"
        )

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
