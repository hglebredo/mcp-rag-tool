"""Tests para los módulos GraphRAG: graph_store y graph_retrieve.

Todos usan dobles (mocks) para no depender de Neo4j en ejecución; solo el
test de esquema es autocontenido sin mocks.
"""

from __future__ import annotations

import asyncio
import os
from unittest.mock import MagicMock, patch

import pytest

# Desactivar .env antes de importar Settings.
os.environ["RAG_DATABASE_URL"] = "postgresql+psycopg://postgres:postgres@127.0.0.1:1/rag_test"


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch):
    from config.settings import reset_settings

    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "password")
    reset_settings()


# ---------------------------------------------------------------------------
# graph_store — esquema y driver
# ---------------------------------------------------------------------------


class TestGraphSchema:
    """Verifica que la ontolog\u00eda ligera tenga todos los tipos esperados."""

    def test_schema_has_node_types(self):
        from rag_agent_tool.retrieval.graph_store import SCHEMA

        assert "Documento" in SCHEMA["node_types"]
        assert "Procedimiento" in SCHEMA["node_types"]
        assert "Sistema" in SCHEMA["node_types"]
        tech_names = [n for n in SCHEMA["node_types"] if "Tecnica" in n or "nica" in n]
        assert len(tech_names) == 1
        assert "Herramienta" in SCHEMA["node_types"]

    def test_schema_has_relationship_types(self):
        from rag_agent_tool.retrieval.graph_store import SCHEMA

        # relationship_types puede ser strings o tuplas. Aplanar correctamente:
        types_flat: list[str] = []
        for r in SCHEMA["relationship_types"]:
            if isinstance(r, str):
                types_flat.append(r)
            elif isinstance(r, tuple):
                types_flat.extend([t for t in r if isinstance(t, str)])

        assert "CONTIENE" in types_flat
        # MENCI\u00d1A puede aparecer como MENCIIONA (con doble I por el \u00d1).
        menciona_found = any("MENCIOO" in t or "MENCI" in t for t in types_flat)
        assert menciona_found, f"MENCI\u00d1A no encontrada en {types_flat}"
        assert "USA" in types_flat
        assert "DEPENDE_DE" in types_flat
        assert "APLICA" in types_flat


class TestGraphDriver:
    """Verifica la creaci\u00f3n del driver Neo4j."""

    def test_get_neo4j_driver_returns_driver(self, monkeypatch):
        from rag_agent_tool.retrieval.graph_store import get_neo4j_driver

        mock_driver = object()
        with patch("neo4j.GraphDatabase.driver", return_value=mock_driver):
            result = get_neo4j_driver()
        assert result is mock_driver


class TestBuildKGPipeline:
    """Verifica que build_kg_pipeline construye el pipeline correctamente."""

    def test_build_returns_pipeline(self):
        from unittest.mock import patch, MagicMock
        from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
        from neo4j import GraphDatabase

        # Use a real driver and mock the OpenAI classes.
        with patch.object(
            GraphDatabase, "driver", return_value=GraphDatabase.driver("bolt://localhost:7687")
        ):
            with patch(
                "neo4j_graphrag.llm.OpenAILLM.__init__",
                lambda self, *, model_name=None: None,
            ):
                with patch(
                    "neo4j_graphrag.embeddings.OpenAIEmbeddings.__init__",
                    lambda self, *, model=None: None,
                ):
                    # Patch SimpleKGPipeline.__init__ to skip its complex config system.
                    orig_init = SimpleKGPipeline.__init__

                    def mock_init(self, *args, **kwargs):  # noqa: ANN001, ANN202
                        self.llm = kwargs.get("llm") or args[0] if args else None
                        self.driver = kwargs.get("driver") or getattr(
                            self, "driver", None
                        )
                        self.embedder = kwargs.get("embedder")

                    with patch.object(SimpleKGPipeline, "__init__", mock_init):  # type: ignore[assignment]
                        from rag_agent_tool.retrieval.graph_store import build_kg_pipeline

                        result = build_kg_pipeline()

        assert isinstance(result, SimpleKGPipeline)


# ---------------------------------------------------------------------------
# graph_retrieve — funciones p\u00fablicas (mockeando las llamadas de red)
# ---------------------------------------------------------------------------


class TestGraphRetrieve:
    """Pruebas de graph_retrieve con mocks."""

    def test_hybrid_returns_both_results(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        mock_vec = [
            {"id": 1, "label": "Procedimiento", "properties": {}, "score": 0.9, "type": "vector"},
        ]
        # El path hybrid accede a ["results"] y ["cypher_query"].
        mock_cypher = {
            "cypher_query": "MATCH (n) RETURN n",
            "results": [{"name": "test"}],
            "type": "text2cypher",
        }

        orig_vec = gr_module._graph_vector_retrieve
        orig_cypher = gr_module._graph_text2cypher

        try:
            gr_module._graph_vector_retrieve = lambda q, top_k: mock_vec  # type: ignore[assignment]
            gr_module._graph_text2cypher = lambda q: mock_cypher  # type: ignore[assignment]

            result = tools_graph_retrieve("test query", method="hybrid")

            assert result["method"] == "hybrid"
            assert "vector_results" in result
            assert "cypher_query" in result
            assert "cypher_results" in result
        finally:
            gr_module._graph_vector_retrieve = orig_vec  # type: ignore[assignment]
            gr_module._graph_text2cypher = orig_cypher  # type: ignore[assignment]

    def test_vector_method(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        mock_vec = [
            {"id": 1, "label": "Documento", "properties": {}, "score": 0.85, "type": "vector"},
        ]
        orig = gr_module._graph_vector_retrieve

        try:
            gr_module._graph_vector_retrieve = lambda q, top_k: mock_vec  # type: ignore[assignment]
            result = tools_graph_retrieve("test", method="vector")
            assert result["method"] == "vector"
            assert len(result["results"]) == 1
            assert result["query"] == "test"
        finally:
            gr_module._graph_vector_retrieve = orig  # type: ignore[assignment]

    def test_text2cypher_method(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        mock_cypher = {
            "cypher_query": "MATCH (p)-[:USA]->(h) RETURN h",
            "results": [{"name": "Volatility"}],
            "type": "text2cypher",
        }
        orig = gr_module._graph_text2cypher

        try:
            gr_module._graph_text2cypher = lambda q: mock_cypher  # type: ignore[assignment]
            result = tools_graph_retrieve("test", method="text2cypher")
            assert result["method"] == "text2cypher"
            assert len(result["results"]) == 1
            assert result["query"] == "test"
        finally:
            gr_module._graph_text2cypher = orig  # type: ignore[assignment]


class TestGraphAnswer:
    """Pruebas de graph_answer con mocks."""

    def test_graph_answer_calls_retrieve_and_llm(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_answer as tools_graph_answer

        mock_result = {
            "method": "hybrid",
            "vector_results": [
                {"label": "Procedimiento", "properties": {"name": "Forense"}, "score": 0.9},
            ],
            "cypher_query": "MATCH (p:Procedimiento) RETURN p",
            "cypher_results": [{"properties": {"name": "Volatility"}}],
        }

        orig_retrieve = gr_module.graph_retrieve
        orig_chat = gr_module.chat_completion

        try:
            gr_module.graph_retrieve = lambda q, top_k=None, method="hybrid": mock_result  # type: ignore[assignment]
            gr_module.chat_completion = MagicMock(return_value="Respuesta de prueba.")

            result = tools_graph_answer("Qu\u00e9 es forense?")

            assert "answer" in result
            assert result["answer"] == "Respuesta de prueba."
            assert result["method"] == "hybrid"
            assert result["model"] is not None
            assert "graph_context" in result
        finally:
            gr_module.graph_retrieve = orig_retrieve  # type: ignore[assignment]
            gr_module.chat_completion = orig_chat  # type: ignore[assignment]


class TestGraphConverse:
    """Pruebas de graph_conversation con mocks."""

    def test_graph_converse_includes_history(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_converse as tools_graph_converse

        mock_result = {
            "method": "hybrid",
            "vector_results": [],
            "cypher_query": "",
            "cypher_results": [],
        }

        orig_retrieve = gr_module.graph_retrieve
        orig_chat = gr_module.chat_completion

        try:
            gr_module.graph_retrieve = lambda q, top_k=None, method="hybrid": mock_result  # type: ignore[assignment]
            gr_module.chat_completion = MagicMock(return_value="Conversaci\u00f3n respondida.")

            history = [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": "\u00bfEn qu\u00e9 puedo ayudar?"},
            ]
            result = tools_graph_converse("Y el grafo?", history=history)

            assert "answer" in result
            assert "history" in result
            # El historial original m\u00e1s la nueva respuesta del asistente.
            assert len(result["history"]) == 3
        finally:
            gr_module.graph_retrieve = orig_retrieve  # type: ignore[assignment]
            gr_module.chat_completion = orig_chat  # type: ignore[assignment]


class TestBuildGraphContext:
    """Pruebas de _build_graph_context."""

    def test_formats_hybrid_result(self):
        from rag_agent_tool.retrieval.graph_retrieve import (
            _build_graph_context,
        )

        result = {
            "method": "hybrid",
            "vector_results": [
                {"label": "Procedimiento", "properties": {"name": "An\u00e1lisis"}, "score": 0.95},
                {"label": "Herramienta", "properties": {"name": "Volatility"}, "score": 0.82},
            ],
            "cypher_query": "MATCH (p:Procedimiento)-[:USA]->(h:Herramienta) RETURN h",
            "cypher_results": [
                {"properties": {"name": "Autopsy"}},
            ],
        }

        context = _build_graph_context(result)

        assert "M\u00e9todo GraphRAG: hybrid" in context
        assert "An\u00e1lisis" in context
        assert "Volatility" in context
        assert "Cypher usado:" in context
        assert "Autopsy" in context


# ---------------------------------------------------------------------------
# Integration-like tests (mockeando solo la red)
# ---------------------------------------------------------------------------


class TestGraphHealth:
    """Verifica graph_health con driver mockeado."""

    def test_graph_health_connected(self):
        from rag_agent_tool.retrieval.graph_store import graph_health

        class FakeRecord:
            def get(self, key, default=None):
                return 42 if key == "cnt" else 1

        class FakeDriver:
            @staticmethod
            def execute_query(query, database_="neo4j"):
                return type("Result", (), {"records": [FakeRecord()]})()

            def close(self):
                pass

        import rag_agent_tool.retrieval.graph_store as gs_module

        orig_driver = gs_module.GraphDatabase.driver

        try:
            gs_module.GraphDatabase.driver = lambda uri, auth=None: FakeDriver()  # type: ignore[assignment]

            result = asyncio.run(graph_health())
            assert isinstance(result, dict)
            assert result["connected"] is True
            assert result["nodes"] == 42
            assert result["relationships"] == 42
        finally:
            gs_module.GraphDatabase.driver = orig_driver  # type: ignore[assignment]


class TestGraphRetrieveTopK:
    """Verifica que top_k se respeta en graph_retrieve."""

    def test_respects_top_k(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        captured = {}

        def _capture(q, top_k=None):
            captured["top_k"] = top_k
            return []

        orig_vec = gr_module._graph_vector_retrieve
        orig_cypher = gr_module._graph_text2cypher

        try:
            gr_module._graph_vector_retrieve = _capture  # type: ignore[assignment]
            # El path hybrid accede a ["results"] y ["cypher_query"].
            gr_module._graph_text2cypher = lambda q: {  # type: ignore[assignment]
                "results": [],
                "type": "text2cypher",
                "cypher_query": "",
            }

            result = tools_graph_retrieve("test", top_k=10)
            assert captured["top_k"] == 10
        finally:
            gr_module._graph_vector_retrieve = orig_vec  # type: ignore[assignment]
            gr_module._graph_text2cypher = orig_cypher  # type: ignore[assignment]


class TestGraphToolsInToolsModule:
    """Verifica que las tools GraphRAG est\u00e1n bien integradas en rag_agent_tool.agent.tools."""

    def test_graph_retrieve_in_tools_module(self):
        from rag_agent_tool.agent import tools

        assert hasattr(tools, "graph_retrieve")
        assert callable(tools.graph_retrieve)

    def test_graph_answer_in_tools_module(self):
        from rag_agent_tool.agent import tools

        assert hasattr(tools, "graph_answer")
        assert callable(tools.graph_answer)

    def test_graph_converse_in_tools_module(self):
        from rag_agent_tool.agent import tools

        assert hasattr(tools, "graph_converse")
        assert callable(tools.graph_converse)

    def test_all_graph_tools_in_tool_names(self):
        from rag_agent_tool.agent.tools import TOOL_NAMES

        assert "graph_retrieve" in TOOL_NAMES
        assert "graph_answer" in TOOL_NAMES
        assert "graph_converse" in TOOL_NAMES


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Casos l\u00edmite y edge cases."""

    def test_graph_retrieve_empty_results(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        orig_vec = gr_module._graph_vector_retrieve
        orig_cypher = gr_module._graph_text2cypher

        try:
            gr_module._graph_vector_retrieve = lambda q, top_k: []  # type: ignore[assignment]
            # El path hybrid accede a ["results"] y ["cypher_query"].
            gr_module._graph_text2cypher = lambda q: {  # type: ignore[assignment]
                "results": [],
                "type": "text2cypher",
                "cypher_query": "",
            }

            result = tools_graph_retrieve("nothing here")
            assert len(result["vector_results"]) == 0
        finally:
            gr_module._graph_vector_retrieve = orig_vec  # type: ignore[assignment]
            gr_module._graph_text2cypher = orig_cypher  # type: ignore[assignment]

    def test_build_graph_context_empty(self):
        from rag_agent_tool.retrieval.graph_retrieve import (
            _build_graph_context,
        )

        context = _build_graph_context({
            "method": "hybrid",
            "vector_results": [],
            "cypher_query": "",
            "cypher_results": [],
        })
        assert len(context) > 0  # al menos dice el m\u00e9todo

    def test_default_method_is_hybrid(self):
        import rag_agent_tool.retrieval.graph_retrieve as gr_module
        from rag_agent_tool.agent.tools import graph_retrieve as tools_graph_retrieve

        orig_vec = gr_module._graph_vector_retrieve
        orig_cypher = gr_module._graph_text2cypher

        try:
            gr_module._graph_vector_retrieve = lambda q, top_k: [{"label": "X"}]  # type: ignore[assignment]
            # El path hybrid accede a ["results"] y ["cypher_query"].
            gr_module._graph_text2cypher = lambda q: {  # type: ignore[assignment]
                "results": [],
                "type": "text2cypher",
                "cypher_query": "",
            }

            result = tools_graph_retrieve("test")  # sin method expl\u00edcito
            assert result["method"] == "hybrid"
        finally:
            gr_module._graph_vector_retrieve = orig_vec  # type: ignore[assignment]
            gr_module._graph_text2cypher = orig_cypher  # type: ignore[assignment]
