"""Loaders multi-formato: PDF, DOCX, TXT, MD, CSV, XLSX, HTML y URLs."""

from __future__ import annotations

import csv
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from docx import Document
from openpyxl import load_workbook

try:
    from pypdf import PdfReader
except ImportError:  # compatibilidad con instalaciones antiguas
    from PyPDF2 import PdfReader

from config.settings import get_settings


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)

    def get_text(self) -> str:
        return "\n".join(self.parts)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _load_csv(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.reader(fh)
        out = StringIO()
        for row in reader:
            out.write(" | ".join(row))
            out.write("\n")
        return out.getvalue()


def _load_xlsx(path: Path) -> str:
    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    parts: list[str] = []
    for sheet in wb.worksheets:
        parts.append(f"# Sheet: {sheet.title}")
        for row in sheet.iter_rows(values_only=True):
            values = ["" if v is None else str(v) for v in row]
            if any(v.strip() for v in values):
                parts.append(" | ".join(values))
    return "\n".join(parts)


def _load_html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def _load_url(url: str) -> str:
    settings = get_settings()
    if not settings.allow_web:
        raise PermissionError("RAG_ALLOW_WEB=false: la ingesta desde URL está deshabilitada")
    with httpx.Client(timeout=settings.request_timeout_seconds, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "html" in content_type or resp.text.lstrip().startswith("<"):
            return _load_html_text(resp.text)
        return resp.text


def load_source(source: str) -> str:
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        return _load_url(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Fuente no encontrada: {source}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix == ".csv":
        return _load_csv(path)
    if suffix == ".xlsx":
        return _load_xlsx(path)
    if suffix in {".html", ".htm"}:
        return _load_html_text(path.read_text(encoding="utf-8", errors="ignore"))
    return _load_text(path)
