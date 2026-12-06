"""Pipeline end-to-end (ingesta → retrieve → answer → evaluate) con mocks.

Ejecuta cada paso con sus fronteras simuladas (embeddings, sesión de BD y LLM)
para verificar que el pipeline completo produce resultados coherenes:
ingesta de un texto, chunks recuperados, respuesta con citas y métricas de
evaluación.
"""

from __future__ import annotations

from contextlib import contextmanager

from rag_agent_tool.evaluation.metrics import evaluate_answer
from rag_agent_tool.generation import Generator
from rag_agent_tool.ingestion.ingest import ingest_text
from rag_agent_tool.retrieval.retrieve import retrieve

# ---------------------------------------------------------------------------
# Fakes de sesión
# ---------------------------------------------------------------------------


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows

    def scalar_one_or_none(self):
        return None


class FakeChunkRow:
    """Chunk-like object: retrieve accede a sus atributos."""

    def __init__(self, data):
        self.id = data["id"]
        self.source = data["source"]
        self.content = data["content"]
        self.metadata_ = data.get("metadata", {})


class FakeRetrieveSession:
    """Sesión falsa para retrieve: cualquier execute devuelve el chunk."""

    def __init__(self, chunk):
        self._chunk = chunk

    def execute(self, statement):
        return FakeResult([(FakeChunkRow(self._chunk), 0.1)])


class FakeIngestSession:
    def __init__(self):
        self.added = []

    def execute(self, statement):
        pass

    def add(self, obj):
        self.added.append(obj)


# ---------------------------------------------------------------------------
# Helpers de monkeypatch
# ---------------------------------------------------------------------------


def _patch_ingest(monkeypatch):
    def fake_embed(chunks):
        return [[0.0, 0.0] for _ in chunks]

    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.embed_chunks", fake_embed)
    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.init_db", lambda *a, **k: None)

    @contextmanager
    def fake_scope(*args, **kwargs):
        yield FakeIngestSession()

    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.session_scope", fake_scope)


def _patch_retrieve(monkeypatch, chunk):
    @contextmanager
    def fake_scope(*args, **kwargs):
        yield FakeRetrieveSession(chunk)

    monkeypatch.setattr("rag_agent_tool.retrieval.retrieve.session_scope", fake_scope)
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.init_db", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "rag_agent_tool.retrieval.retrieve.embed_texts",
        lambda texts: [[0.1, 0.0]] * len(texts),
    )


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def test_e2e_pipeline_ingest_retrieve_answer_evaluate(monkeypatch, settings_env):
    settings_env(RAG_CACHE_ENABLED="false")

    # Paso 1: ingesta de un texto (embeddings simulados).
    _patch_ingest(monkeypatch)
    ingest_result = ingest_text(
        "El servidor MCP expone herramientas. " * 10, "doc.txt", format="txt"
    )
    assert ingest_result["status"] == "ok"
    assert ingest_result["chunks"] > 0

    # Un chunk de la ingesta como contexto fijo para retrieve/answer/evaluate.
    chunk = {
        "id": 1,
        "source": "doc.txt",
        "content": "El servidor MCP expone herramientas.",
        "score": 0.9,
        "metadata": {},
    }

    # Paso 2: retrieve (con la sesión simulada).
    _patch_retrieve(monkeypatch, chunk)
    retrieved = retrieve("herramientas", top_k=5)
    assert retrieved == [chunk]

    # Paso 3: answer vía Generator (chat simulado, respuesta con cita [1]).
    monkeypatch.setattr(
        "rag_agent_tool.generation.generator.chat_completion",
        lambda messages: "El servidor expone herramientas [1].",
    )
    gen = Generator()
    answer_result = gen.answer(
        "¿cuántas herramientas?", chunks=retrieved, temperature=0.0
    )
    assert "[1]" in answer_result["answer"]
    assert [s["index"] for s in answer_result["sources"]] == [1]

    # Paso 4: evaluate con el contexto recuperado y la respuesta.
    responses = [
        '{"verdicts": [{"id": 1, "verdict": 1}]}',  # context_precision
        '{"verdicts": [{"id": 1, "verdict": 1}]}',  # recall
        '{"statements": ["s1"]}',  # faithfulness: descomposición
        '{"verdicts": [{"id": 1, "verdict": 1}]}',  # faithfulness: veredictos
        '{"relevant": true, "reason": "ok"}',  # answer_relevance
        '{"hallucinations": []}',  # hallucination_count
    ]

    def fake_chat(prompt: str) -> str:
        assert responses, "Mock de evaluación agotado"
        return responses.pop(0)

    metrics = evaluate_answer(
        "¿cuántas herramientas?",
        answer_result["answer"],
        [chunk["content"]],
        chat=fake_chat,
    )
    assert set(metrics) == {
        "context_precision",
        "recall",
        "faithfulness",
        "answer_relevance",
        "hallucination_count",
    }
    assert metrics["context_precision"]["verdicts"] == [1]
    assert metrics["recall"]["relevant_count"] == 1
    assert metrics["faithfulness"]["score"] == 1.0
    assert metrics["answer_relevance"]["relevant"] is True
    assert metrics["hallucination_count"]["count"] == 0
