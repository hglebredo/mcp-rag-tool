"""Scraping BFS con opción de guardar el texto e indexarlo."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from config.settings import get_settings
from rag_agent_tool.ingestion.ingest import ingest_text
from rag_agent_tool.ingestion.loaders import is_url
from rag_agent_tool.ingestion.scraping.crawler import iter_pages


def _page_filename(url: str) -> str:
    """Nombre estable y único por URL (evita que dos páginas se sobrescriban)."""
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"page-{digest}.txt"


def scrape(
    url: str,
    *,
    max_depth: int | None = None,
    max_pages: int | None = None,
    save: bool = False,
    ingest: bool = False,
) -> dict[str, Any]:
    """Rastrea `url` en anchura y opcionalmente guarda e indexa cada página."""
    settings = get_settings()
    if not settings.allow_scraping:
        return {
            "url": url,
            "status": "disabled",
            "reason": "RAG_ALLOW_SCRAPING=false",
            "pages": [],
        }
    if not is_url(url):
        raise ValueError("url debe empezar por http:// o https://")

    depth_limit = settings.scrape_max_depth if max_depth is None else max_depth
    page_limit = settings.scrape_max_pages if max_pages is None else max_pages
    save_dir = Path(settings.scrape_dir).expanduser()
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    for page in iter_pages(
        url,
        max_depth=depth_limit,
        max_pages=page_limit,
        timeout=settings.scraping_timeout_seconds,
        user_agent=settings.scraping_user_agent,
    ):
        item: dict[str, Any] = {
            "url": page["url"],
            "depth": page["depth"],
            "status": page["status"],
        }
        if page["status"] == "error":
            item["error"] = page["error"]
            pages.append(item)
            continue

        text = page["text"]
        item["chars"] = len(text)
        if save:
            path = save_dir / _page_filename(page["url"])
            path.write_text(text, encoding="utf-8")
            item["saved_path"] = str(path)
        if ingest:
            item["ingest"] = ingest_text(text, page["url"], format="url")
        pages.append(item)

    return {
        "url": url,
        "status": "ok",
        "max_depth": depth_limit,
        "max_pages": page_limit,
        "pages": pages,
        "visited": len(pages),
    }
