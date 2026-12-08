"""Loaders multi-formato: PDF, DOCX, TXT, MD, CSV, XLSX/XLS, HTML y URLs."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, FeatureNotFound
from docx import Document

try:
    from pypdf import PdfReader
except ImportError:  # compatibilidad con instalaciones antiguas
    from PyPDF2 import PdfReader  # type: ignore[no-redef]

from config.settings import get_settings

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".xlsx",
    ".xls",
    ".html",
    ".htm",
}


def is_url(source: str) -> bool:
    """Solo `http`/`https`; evita confundir rutas de Windows (`C:\\...`) con URLs."""
    return urlparse(source).scheme in {"http", "https"}


def resolve_source_path(source: str) -> Path:
    """Resuelve una ruta absoluta, relativa al cwd o relativa a `RAG_SOURCES_DIR`."""
    path = Path(source).expanduser()
    if path.exists():
        return path
    candidate = Path(get_settings().sources_dir).expanduser() / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Fuente no encontrada: {source} (tampoco en {get_settings().sources_dir})"
    )


def list_source_files(directory: str | Path) -> list[Path]:
    """Lista recursivamente los archivos soportados de un directorio."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Directorio de fuentes no encontrado: {root}")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def source_format(source: str) -> str:
    """Etiqueta de formato usada en los metadatos de cada chunk."""
    if is_url(source):
        return "url"
    suffix = Path(urlparse(source).path).suffix.lower().lstrip(".")
    return suffix or "text"


def _load_text(path: Path) -> str:
    """Lee texto en UTF-8 (con BOM) y cae a latin-1 si hay bytes inválidos."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _load_pdf_reader(reader: PdfReader) -> str:
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_pdf(path: Path) -> str:
    return _load_pdf_reader(PdfReader(str(path)))


def _load_pdf_bytes(data: bytes) -> str:
    return _load_pdf_reader(PdfReader(BytesIO(data)))


def _load_docx(path: Path) -> str:
    document = Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _dataframe_to_text(dataframe) -> str:
    lines = [" | ".join(str(column) for column in dataframe.columns)]
    for row in dataframe.itertuples(index=False, name=None):
        lines.append(" | ".join("" if value is None else str(value) for value in row))
    return "\n".join(lines)


def _load_csv(path: Path) -> str:
    import pandas as pd

    try:
        dataframe = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except UnicodeDecodeError:
        dataframe = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="latin-1",
        )
    return _dataframe_to_text(dataframe)


def _load_excel(path: Path) -> str:
    import pandas as pd

    sheets = pd.read_excel(
        path,
        sheet_name=None,
        dtype=str,
        keep_default_na=False,
    )
    parts: list[str] = []
    for name, dataframe in sheets.items():
        parts.append(f"# Sheet: {name}")
        parts.append(_dataframe_to_text(dataframe))
    return "\n".join(parts)


def _soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _load_html_text(html: str) -> str:
    soup = _soup(html)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def _load_url(url: str) -> str:
    settings = get_settings()
    if not settings.allow_web:
        raise PermissionError("RAG_ALLOW_WEB=false: la ingesta desde URL está deshabilitada")
    headers = {"User-Agent": settings.scraping_user_agent}
    with httpx.Client(
        timeout=settings.request_timeout_seconds,
        follow_redirects=True,
        headers=headers,
    ) as client:
        response = client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if (
            response.content.startswith(b"%PDF-")
            or "application/pdf" in content_type
            or urlparse(url).path.lower().endswith(".pdf")
        ):
            return _load_pdf_bytes(response.content)
        if (
            "html" in content_type
            or "xml" in content_type
            or response.text.lstrip().startswith("<")
        ):
            return _load_html_text(response.text)
        return response.text


def load_source(source: str) -> str:
    """Carga una fuente y devuelve su texto plano."""
    if is_url(source):
        return _load_url(source)

    path = resolve_source_path(source)
    if path.is_dir():
        raise IsADirectoryError(f"La fuente es un directorio: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix == ".csv":
        return _load_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return _load_excel(path)
    if suffix in {".html", ".htm"}:
        return _load_html_text(_load_text(path))
    return _load_text(path)
