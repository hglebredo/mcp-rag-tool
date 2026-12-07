"""FEAT002: ingesta multi-formato, dedup, idempotencia, scraping y endpoints."""

from __future__ import annotations

from contextlib import contextmanager

import httpx
import pandas as pd
import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook

from api.app import app
from rag_agent_tool.ingestion import loaders
from rag_agent_tool.ingestion.dedup import dedup_chunks
from rag_agent_tool.ingestion.ingest import (
    ingest_directory,
    ingest_source,
    ingest_text,
    reingest,
)
from rag_agent_tool.ingestion.preprocessing import preprocess_text
from rag_agent_tool.ingestion.scrape import scrape
from rag_agent_tool.ingestion.semantic_chunking import semantic_chunk_text


def test_loaders_read_supported_formats(tmp_path):
    txt = tmp_path / "nota.txt"
    txt.write_text("Hola desde TXT", encoding="utf-8")
    assert loaders.load_source(str(txt)) == "Hola desde TXT"

    markdown = tmp_path / "nota.md"
    markdown.write_text("# Título\n\nCuerpo", encoding="utf-8")
    assert "Cuerpo" in loaders.load_source(str(markdown))

    csv_path = tmp_path / "datos.csv"
    csv_path.write_text("name,age\nAda,36\n", encoding="utf-8")
    csv_text = loaders.load_source(str(csv_path))
    assert "name | age" in csv_text
    assert "Ada | 36" in csv_text

    html = tmp_path / "pagina.html"
    html.write_text(
        "<html><body><script>ignorar</script><h1>Hola HTML</h1></body></html>",
        encoding="utf-8",
    )
    html_text = loaders.load_source(str(html))
    assert "Hola HTML" in html_text
    assert "ignorar" not in html_text

    docx_path = tmp_path / "documento.docx"
    document = Document()
    document.add_paragraph("Párrafo DOCX")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "celda A"
    table.cell(0, 1).text = "celda B"
    document.save(docx_path)
    docx_text = loaders.load_source(str(docx_path))
    assert "Párrafo DOCX" in docx_text
    assert "celda A | celda B" in docx_text

    xlsx_path = tmp_path / "libro.xlsx"
    workbook = Workbook()
    workbook.active.append(["col1", "col2"])
    workbook.active.append(["uno", "dos"])
    workbook.save(xlsx_path)
    xlsx_text = loaders.load_source(str(xlsx_path))
    assert "# Sheet:" in xlsx_text
    assert "col1 | col2" in xlsx_text
    assert "uno | dos" in xlsx_text


def test_xls_dispatches_to_pandas_excel_loader(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy.xls"
    legacy.write_bytes(b"placeholder")
    calls: dict[str, str] = {}

    def fake_read_excel(path, **kwargs):
        calls["path"] = str(path)
        return {"Hoja1": pd.DataFrame([["valor", "otro"]], columns=["col", "col2"])}

    monkeypatch.setattr("pandas.read_excel", fake_read_excel)
    text = loaders.load_source(str(legacy))
    assert calls["path"].endswith("legacy.xls")
    assert "col | col2" in text
    assert "valor | otro" in text


def test_load_source_resolves_relative_to_sources_dir(tmp_path, settings_env):
    (tmp_path / "manual.txt").write_text("desde RAG_SOURCES_DIR", encoding="utf-8")
    settings_env(RAG_SOURCES_DIR=str(tmp_path))
    assert loaders.load_source("manual.txt") == "desde RAG_SOURCES_DIR"


def test_url_loader_requires_allow_web(settings_env):
    settings_env(RAG_ALLOW_WEB="false")
    with pytest.raises(PermissionError):
        loaders.load_source("https://example.com/doc")


def test_preprocess_text_normalizes_whitespace_and_controls():
    raw = "  Hola\r\n\r\n\r\n\tMundo\x00  "
    assert preprocess_text(raw) == "Hola\n\nMundo"
    assert preprocess_text("") == ""


def test_dedup_chunks_removes_empty_and_repeated():
    assert dedup_chunks(["Uno dos", " Uno   DOS ", "", "Tres"]) == ["Uno dos", "Tres"]


def test_semantic_chunking_falls_back_without_embedder():
    text = "Frase uno. Frase dos. Frase tres."
    assert semantic_chunk_text(text, chunk_size=1000, chunk_overlap=0) == [text]


def test_semantic_chunking_splits_on_low_similarity():
    text = "Primera frase larga. Segunda frase larga. Tercera frase larga."
    vectors = [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]]
    chunks = semantic_chunk_text(
        text,
        chunk_size=80,
        chunk_overlap=0,
        embed=lambda _: vectors,
    )
    assert len(chunks) == 2
    assert "Primera frase larga" in chunks[0]
    assert "Tercera frase larga" in chunks[1]


class FakeSession:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.statements: list[str] = []

    def execute(self, statement) -> None:
        self.statements.append(str(statement))

    def add(self, obj: object) -> None:
        self.added.append(obj)


def test_ingest_text_is_idempotent_and_invalidates_cache(monkeypatch):
    session = FakeSession()

    @contextmanager
    def fake_scope(*args, **kwargs):
        yield session

    def fake_embed(chunks):
        return [[0.0, 0.0] for _ in chunks]

    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.session_scope", fake_scope)
    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.init_db", lambda *a, **k: None)
    monkeypatch.setattr("rag_agent_tool.ingestion.ingest.embed_chunks", fake_embed)

    first = ingest_text("Texto de prueba. " * 200, "doc.txt", format="txt")
    assert first["status"] == "ok"
    assert first["chunks"] > 1
    assert len(session.added) == first["chunks"]
    assert any("DELETE FROM chunks" in sql for sql in session.statements)
    assert any("DELETE FROM cache" in sql for sql in session.statements)

    chunk = session.added[0]
    assert chunk.metadata_["source"] == "doc.txt"
    assert chunk.metadata_["format"] == "txt"
    assert chunk.metadata_["chunk_index"] == 0

    before = len(session.added)
    second = ingest_text("Texto de prueba. " * 200, "doc.txt", format="txt")
    assert len(session.added) - before == second["chunks"]
    chunk_deletes = [sql for sql in session.statements if "DELETE FROM chunks" in sql]
    assert len(chunk_deletes) == 2

    empty = ingest_text("", "doc.txt", format="txt")
    assert empty["status"] == "empty"
    assert empty["chunks"] == 0
    assert len([sql for sql in session.statements if "DELETE FROM chunks" in sql]) == 3


def test_ingest_directory_isolates_failures(tmp_path, monkeypatch):
    (tmp_path / "ok.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "bad.pdf").write_bytes(b"no es un pdf")

    def fake_ingest_source(source, *, collection=None):
        if source.endswith("bad.pdf"):
            raise RuntimeError("pdf corrupto")
        return {"source": source, "chunks": 2}

    monkeypatch.setattr(
        "rag_agent_tool.ingestion.ingest.ingest_source", fake_ingest_source
    )
    result = ingest_directory(tmp_path)
    assert result["status"] == "partial"
    assert result["sources"] == 1
    assert result["chunks"] == 2
    assert result["errors"][0]["source"].endswith("bad.pdf")


def test_ingest_source_dispatches_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "rag_agent_tool.ingestion.ingest.ingest_directory",
        lambda path, collection=None: {"directory": str(path), "sources": 0},
    )
    result = ingest_source(str(tmp_path))
    assert result["directory"] == str(tmp_path)


def test_reingest_with_source_delegates_to_ingest(monkeypatch):
    monkeypatch.setattr(
        "rag_agent_tool.ingestion.ingest.ingest",
        lambda source, collection=None: {"source": source, "chunks": 1, "status": "ok"},
    )
    result = reingest(source="manual.pdf")
    assert result["source"] == "manual.pdf"


def _fake_client(handler):
    def factory(*, timeout, user_agent):
        return httpx.Client(
            transport=httpx.MockTransport(handler),
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": user_agent},
        )

    return factory


def test_scrape_bfs_limits_domain_and_depth(tmp_path, monkeypatch, settings_env):
    pages = {
        "/": '<a href="/a">A</a><a href="/b">B</a>'
        '<a href="https://otro.example/x">X</a><p>Inicio</p>',
        "/a": '<a href="/a2">A2</a><p>Página A</p>',
        "/a2": "<p>Página A2</p>",
        "/b": "<p>Página B</p>",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = pages.get(request.url.path)
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, html=body)

    monkeypatch.setattr(
        "rag_agent_tool.ingestion.scraping.crawler._make_client",
        _fake_client(handler),
    )
    ingested: list[str] = []
    monkeypatch.setattr(
        "rag_agent_tool.ingestion.scrape.ingest_text",
        lambda text, source, format="url": ingested.append(source) or {"chunks": 1},
    )
    settings_env(
        RAG_ALLOW_SCRAPING="true",
        RAG_SCRAPING_MAX_DEPTH="1",
        RAG_SCRAPING_MAX_PAGES="10",
        RAG_SCRAPING_DIR=str(tmp_path / "scraped"),
    )

    result = scrape("https://example.com/", save=True, ingest=True)

    assert result["status"] == "ok"
    assert result["visited"] == 3
    assert {page["url"] for page in result["pages"]} == {
        "https://example.com/",
        "https://example.com/a",
        "https://example.com/b",
    }
    assert all(page["status"] == "ok" for page in result["pages"])
    assert len(ingested) == 3
    saved = list((tmp_path / "scraped").iterdir())
    assert len(saved) == 3


def test_scrape_does_not_overwrite_pages_between_runs(
    tmp_path, monkeypatch, settings_env
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, html=f"<p>Página {request.url.path}</p>")

    monkeypatch.setattr(
        "rag_agent_tool.ingestion.scraping.crawler._make_client",
        _fake_client(handler),
    )
    save_dir = tmp_path / "scraped"
    settings_env(
        RAG_ALLOW_SCRAPING="true",
        RAG_SCRAPING_MAX_DEPTH="0",
        RAG_SCRAPING_MAX_PAGES="1",
        RAG_SCRAPING_DIR=str(save_dir),
    )

    scrape("https://a.example/", save=True)
    scrape("https://b.example/", save=True)

    assert len(list(save_dir.iterdir())) == 2


def test_scrape_respects_disabled_flag(settings_env):
    settings_env(RAG_ALLOW_SCRAPING="false")
    result = scrape("https://example.com/")
    assert result["status"] == "disabled"
    assert result["pages"] == []


def test_scrape_rejects_non_http_url(settings_env):
    settings_env(RAG_ALLOW_SCRAPING="true")
    with pytest.raises(ValueError):
        scrape("file:///etc/passwd")


def test_api_ingest_endpoint(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        "api.app.ingest",
        lambda source: calls.update(source=source) or {"source": source, "chunks": 3},
    )
    with TestClient(app) as client:
        response = client.post("/ingest", json={"source": "manual.pdf"})
    assert response.status_code == 200
    assert response.json()["chunks"] == 3
    assert calls["source"] == "manual.pdf"


def test_api_scrape_endpoint(monkeypatch):
    kwargs: dict = {}
    monkeypatch.setattr(
        "api.app.scrape",
        lambda url, **options: kwargs.update(url=url, **options) or {"url": url},
    )
    with TestClient(app) as client:
        response = client.post(
            "/scrape",
            json={"url": "https://example.com", "max_depth": 1, "ingest": True},
        )
    assert response.status_code == 200
    assert kwargs == {
        "url": "https://example.com",
        "max_depth": 1,
        "max_pages": None,
        "save": False,
        "ingest": True,
    }


def test_api_maps_ingestion_errors(monkeypatch):
    def not_found(source):
        raise FileNotFoundError("no existe")

    monkeypatch.setattr("api.app.ingest", not_found)
    with TestClient(app) as client:
        assert client.post("/ingest", json={"source": "x.pdf"}).status_code == 404

    def forbidden(source):
        raise PermissionError("RAG_ALLOW_WEB=false")

    monkeypatch.setattr("api.app.ingest", forbidden)
    with TestClient(app) as client:
        assert client.post("/ingest", json={"source": "https://x"}).status_code == 403


def test_api_validates_required_fields():
    with TestClient(app) as client:
        assert client.post("/ingest", json={}).status_code == 422
        assert client.post("/scrape", json={"max_depth": 1}).status_code == 422


def test_scraping_configuration_uses_spec_names(settings_env):
    settings = settings_env(
        RAG_SCRAPING_MAX_DEPTH="4",
        RAG_SCRAPING_MAX_PAGES="7",
        RAG_SCRAPING_TIMEOUT="12.5",
        RAG_SCRAPING_DIR="tmp/scraped",
    )
    assert settings.scrape_max_depth == 4
    assert settings.scrape_max_pages == 7
    assert settings.scraping_timeout_seconds == 12.5
    assert settings.scrape_dir == "tmp/scraped"


def test_scraping_configuration_keeps_legacy_aliases(settings_env):
    legacy = settings_env(RAG_SCRAPE_MAX_DEPTH="5", RAG_SCRAPE_MAX_PAGES="9")
    assert legacy.scrape_max_depth == 5
    assert legacy.scrape_max_pages == 9
