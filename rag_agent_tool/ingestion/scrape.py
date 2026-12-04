"""Scraping BFS simple con opción de guardar e indexar."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse

import httpx
from bs4 import BeautifulSoup

from config.settings import get_settings
from rag_agent_tool.ingestion.ingest import ingest_text


def _same_domain(seed: str, candidate: str) -> bool:
    return urlparse(seed).netloc == urlparse(candidate).netloc


def _extract_text_and_links(url: str, html: str) -> tuple[str, list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href:
            continue
        absolute, _ = urldefrag(urljoin(url, href))
        if absolute.startswith(("http://", "https://")):
            links.append(absolute)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True), links


def scrape(
    url: str,
    *,
    max_depth: int | None = None,
    max_pages: int | None = None,
    save: bool = False,
    ingest: bool = False,
) -> dict:
    settings = get_settings()
    if not settings.allow_scraping:
        return {
            "url": url,
            "status": "disabled",
            "reason": "RAG_ALLOW_SCRAPING=false",
            "pages": [],
        }

    depth_limit = settings.scrape_max_depth if max_depth is None else max_depth
    page_limit = settings.scrape_max_pages if max_pages is None else max_pages
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(url, 0)])
    pages: list[dict] = []
    save_dir = Path(settings.scrape_dir)
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=settings.request_timeout_seconds, follow_redirects=True) as client:
        while queue and len(pages) < page_limit:
            current, depth = queue.popleft()
            if current in visited or depth > depth_limit:
                continue
            visited.add(current)
            try:
                resp = client.get(current)
                resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                pages.append({"url": current, "depth": depth, "status": "error", "error": str(exc)})
                continue

            text, links = _extract_text_and_links(current, resp.text)
            item: dict = {"url": current, "depth": depth, "status": "ok", "chars": len(text)}
            if save:
                name = f"page-{len(pages)+1}.txt"
                path = save_dir / name
                path.write_text(text, encoding="utf-8")
                item["saved_path"] = str(path)
            if ingest:
                item["ingest"] = ingest_text(text, current)
            pages.append(item)

            if depth < depth_limit:
                for link in links:
                    if link not in visited and _same_domain(url, link):
                        queue.append((link, depth + 1))

    return {
        "url": url,
        "status": "ok",
        "max_depth": depth_limit,
        "max_pages": page_limit,
        "pages": pages,
        "visited": len(visited),
    }
