"""US003 / FEAT003: indexar un documento largo verificando el chunking inteligente.

Prueba cortes por párrafo/frase con solapamiento, chunking semántico y que la
configuración RAG_CHUNK_SIZE / RAG_CHUNK_OVERLAP se respeta en la ingesta.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from config.settings import get_settings, reset_settings
from rag_agent_tool.ingestion.chunking import chunk_text
from rag_agent_tool.ingestion.ingest import ingest_text
from rag_agent_tool.ingestion.semantic_chunking import semantic_chunk_text


def test_chunk_text_cuts_by_paragraph_and_respects_size():
    text = (
        "Párrafo corto.\n\n"
        "Este es un párrafo más largo que se va a partir en varias frases. "
        "Tiene suficiente longitud para superar el chunk size. "
        "Y aquí continúa el mismo párrafo con más contenido.\n\n"
        "Tercer párrafo independiente."
    )
    chunks = chunk_text(text, chunk_size=60, chunk_overlap=10)

    assert chunks, "debe producir al menos un chunk"
    for chunk in chunks:
        assert len(chunk) <= 60, f"chunk excede chunk_size: {chunk!r}"
    # El tercer párrafo independiente debe aparecer íntegro en algún chunk.
    assert any("Tercer párrafo independiente" in c for c in chunks)


def test_chunk_text_overlap_is_present():
    text = "A " * 200 + "\n\n" + "B " * 200
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=30)
    assert len(chunks) > 1
    # El solapamiento debe hacer que chunks consecutivos compartan texto.
    tail = chunks[0][-30:]
    assert tail in chunks[1] or chunks[1].startswith(tail.strip())


def test_chunk_text_validation():
    with pytest.raises(ValueError):
        chunk_text("hola", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hola", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        chunk_text("hola", chunk_size=10, chunk_overlap=-1)


def test_semantic_chunking_falls_back_without_embedder():
    text = "Frase uno. Frase dos. Frase tres."
    assert semantic_chunk_text(text, chunk_size=1000, chunk_overlap=0) == [text]


def test_semantic_chunking_splits_on_low_similarity():
    text = "Primera frase larga. Segunda frase larga. Tercera frase larga."
    vectors = [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]]
    chunks = semantic_chunk_text(
        text, chunk_size=80, chunk_overlap=0, embed=lambda _: vectors
    )
    assert len(chunks) == 2
    assert "Primera frase larga" in chunks[0]
    assert "Tercera frase larga" in chunks[1]


def test_settings_read_chunking_variables(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "1500")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "300")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", "768")
    reset_settings()
    try:
        settings = get_settings()
        assert settings.chunk_size == 1500
        assert settings.chunk_overlap == 300
        assert settings.embedding_dim == 768
    finally:
        reset_settings()


class FakeSession:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.statements: list[str] = []

    def execute(self, statement) -> None:
        self.statements.append(str(statement))

    def add(self, obj: object) -> None:
        self.added.append(obj)


def test_ingest_text_produces_chunked_embeddings(monkeypatch):
    """US003: un documento largo se divide en chunks con embeddings y dedup."""
    session = FakeSession()

    @contextmanager
    def fake_scope(*args, **kwargs):
        yield session

    def fake_embed(chunks):
        return [[0.1, 0.2] for _ in chunks]

    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.session_scope", fake_scope)
    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.init_db", lambda *a, **k: None)
    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.embed_chunks", fake_embed)

    largo = (
        "Párrafo uno de contenido. " * 40 + "\n\n" + "Párrafo dos de contenido. " * 40
    )
    result = ingest_text(largo, "manual.txt", format="txt")

    assert result["status"] == "ok"
    assert result["chunks"] > 1
    assert len(session.added) == result["chunks"]
    # Cada chunk guardado tiene su embedding, source e índice.
    for index, chunk in enumerate(session.added):
        assert chunk.source == "manual.txt"
        assert chunk.metadata_["chunk_index"] == index
        assert chunk.embedding == [0.1, 0.2]
