"""GraphRAG: consulta al grafo de Neo4j con VectorRetriever, Text2Cypher y ToolsRetriever.

Complementa la recuperaci\u00f3n vectorial sobre pgvector: mientras ``rag_retrieve``
devuelve chunks por similitud sem\u00e1ntica, estas tools consultan el grafo de
conocimiento con relaciones tipadas entre entidades.
"""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag_agent_tool.generation.generation import Generator
from rag_agent_tool.observability.logging import get_logger
from rag_agent_tool.retrieval.graph_store import build_kg_pipeline, get_neo4j_driver
from rag_agent_tool.utils.llm import chat_completion

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# graph_retrieve  -- recupera contexto del grafo (vectorial + Cypher)
# ---------------------------------------------------------------------------


def _graph_vector_retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Recupera nodos y relaciones relevantes por similitud vectorial en Neo4j."""
    from neo4j_graphrag.embeddings import OpenAIEmbeddings
    from neo4j_graphrag.retrievers.vector import VectorRetriever

    settings = get_settings()
    driver = get_neo4j_driver()
    embedder = OpenAIEmbeddings(model=settings.embedding_model)

    retriever = VectorRetriever(
        driver=driver,
        index_name="graph_vector_index",
        embedder=embedder,
        return_properties=True,
    )

    results = retriever.retrieve(query=query, top_k=top_k)

    items: list[dict[str, Any]] = []
    for r in results:
        items.append(
            {
                "id": getattr(r, "entity_id", None),
                "label": getattr(r, "label", ""),
                "properties": getattr(r, "properties", {}),
                "score": getattr(r, "score", 0.0),
                "type": "vector",
            }
        )

    return items


def _graph_text2cypher(query: str) -> dict[str, Any]:
    """Traduce ``query`` a Cypher y devuelve el resultado estructurado."""
    from neo4j_graphrag.llm import OpenAILLM
    from neo4j_graphrag.retrievers.text2cypher import Text2CypherRetriever

    settings = get_settings()
    driver = get_neo4j_driver()
    llm = OpenAILLM(model_name=settings.llm_model)

    retriever = Text2CypherRetriever(
        driver=driver,
        llm=llm,
        neo4j_schema=None,  # se infiere autom\u00e1ticamente
    )

    result = retriever.retrieve(query=query)

    return {
        "cypher_query": getattr(result, "generated_cypher", ""),
        "results": [dict(r) for r in getattr(result, "results", [])],
        "type": "text2cypher",
    }


def graph_retrieve(
    query: str, top_k: int | None = None, method: str = "hybrid"
) -> dict[str, Any]:
    """Recupera contexto del grafo de conocimiento.

    Args:
        query: Pregunta o t\u00e9rmino de b\u00fasqueda.
        top_k: N\u00famero m\u00e1ximo de resultados (usa RAG_DEFAULT_TOP_K si se omite).
        method: ``vector``, ``text2cypher`` o ``hybrid`` (ambos, combinados).

    Returns:
        Lista de entidades con `id`, `label`, `properties`, `score` y `type`.
    """
    settings = get_settings()
    k = top_k or settings.default_top_k

    if method == "vector":
        results = _graph_vector_retrieve(query, top_k=k)
        return {"query": query, "results": results, "method": "vector"}

    if method == "text2cypher":
        result = _graph_text2cypher(query)
        rows: list[dict[str, Any]] = []
        for r in result["results"]:
            rows.append({"properties": r, "type": "cypher_result"})
        return {
            "query": query,
            "results": rows,
            "method": "text2cypher",
            "cypher_query": result["cypher_query"],
        }

    # hybrid: vector + text2cypher combinados
    vec_results = _graph_vector_retrieve(query, top_k=k)
    cypher_result = _graph_text2cypher(query)
    cypher_rows: list[dict[str, Any]] = [
        {"properties": r, "type": "cypher_result"} for r in cypher_result["results"]
    ]

    return {
        "query": query,
        "vector_results": vec_results,
        "cypher_query": cypher_result["cypher_query"],
        "cypher_results": cypher_rows,
        "method": "hybrid",
    }


# ---------------------------------------------------------------------------
# graph_answer  -- GraphRAG: retriever + LLM para responder preguntas
# ---------------------------------------------------------------------------


def _build_graph_context(retrieve_result: dict[str, Any]) -> str:
    """Formatea el resultado de graph_retrieve como contexto textual para el LLM."""
    lines: list[str] = []

    method = retrieve_result.get("method", "hybrid")
    lines.append(f"M\u00e9todo GraphRAG: {method}\n")

    if "vector_results" in retrieve_result:
        for r in retrieve_result["vector_results"]:
            label = r.get("label", "")
            props = r.get("properties", {})
            score = r.get("score", 0.0)
            prop_str = ", ".join(f"{k}={v}" for k, v in list(props.items())[:5])
            lines.append(f"- [{label}] {prop_str} (score: {score:.3f})")

    if "cypher_results" in retrieve_result:
        if retrieve_result.get("cypher_query"):
            lines.append(f"\nCypher usado:\n```\n{retrieve_result['cypher_query']}\n```")
        for r in retrieve_result["cypher_results"]:
            props = r.get("properties", {})
            prop_str = ", ".join(f"{k}={v}" for k, v in list(props.items())[:5])
            lines.append(f"- {prop_str}")

    return "\n".join(lines)


def graph_answer(
    question: str, top_k: int | None = None, method: str = "hybrid"
) -> dict[str, Any]:
    """Responde una pregunta consultando el grafo de conocimiento.

    Combina la recuperaci\u00f3n del grafo (VectorRetriever + Text2Cypher) con un LLM
    para generar una respuesta fundamentada en las relaciones tipadas.

    Args:
        question: Pregunta del usuario.
        top_k: N\u00famero m\u00e1ximo de resultados del grafo.
        method: M\u00e9todo de recuperaci\u00f3n (``vector``, ``text2cypher``, ``hybrid``).

    Returns:
        ``answer``, contexto graf, y ``metadata`` con m\u00e9todo y modelo.
    """
    settings = get_settings()
    retrieve_result = graph_retrieve(question, top_k=top_k, method=method)
    context = _build_graph_context(retrieve_result)

    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente que responde preguntas bas\u00e1ndote en un grafo de "
                "conocimiento Neo4j. Usa el contexto proporcionado (entidades y relaciones) "
                "para dar respuestas precisas y fundamentadas."
            ),
        },
        {"role": "user", "content": f"Pregunta: {question}\n\nContexto del grafo:\n{context}"},
    ]

    answer = chat_completion(messages, model=settings.llm_model)

    return {
        "answer": answer or "No se pudo generar una respuesta.",
        "graph_context": retrieve_result,
        "method": method,
        "model": settings.llm_model,
        "question": question,
    }


# ---------------------------------------------------------------------------
# graph_converse  -- conversaci\u00f3n ag\u00e9ntica sobre el grafo
# ---------------------------------------------------------------------------


def graph_converse(
    question: str,
    top_k: int | None = None,
    method: str = "hybrid",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Responde en modo conversacional sobre el grafo.

    Args:
        question: Pregunta actual.
        top_k: N\u00famero m\u00e1ximo de resultados del grafo.
        method: M\u00e9todo de recuperaci\u00f3n.
        history: Mensajes previos con ``role`` y ``content``.

    Returns:
        Respuesta fundamentada en el grafo, contexto y metadatos.
    """
    settings = get_settings()
    retrieve_result = graph_retrieve(question, top_k=top_k, method=method)
    context = _build_graph_context(retrieve_result)

    system_msg = {
        "role": "system",
        "content": (
            "Eres un asistente conversacional que responde preguntas bas\u00e1ndote en "
            "un grafo de conocimiento Neo4j. Las relaciones tipadas entre entidades son "
            "clave para responder correctamente."
        ),
    }

    messages: list[dict[str, str]] = [system_msg]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": f"{question}\n\nContexto:\n{context}"})

    answer = chat_completion(messages, model=settings.llm_model)

    return {
        "answer": answer or "No se pudo generar una respuesta.",
        "graph_context": retrieve_result,
        "method": method,
        "model": settings.llm_model,
        "question": question,
        "history": messages if not history else history + [{"role": "assistant", "content": answer}],
    }
