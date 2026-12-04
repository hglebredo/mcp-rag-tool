"""Crawler BFS: descarga páginas y extrae texto/enlaces del mismo dominio."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, FeatureNotFound


def _soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def same_domain(seed: str, candidate: str) -> bool:
    return urlparse(seed).netloc == urlparse(candidate).netloc


def extract_text_and_links(url: str, html: str) -> tuple[str, list[str]]:
    soup = _soup(html)
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        if not href:
            continue
        absolute, _ = urldefrag(urljoin(url, href))
        if absolute.startswith(("http://", "https://")):
            links.append(absolute)
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True), links


def _make_client(*, timeout: float, user_agent: str) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": user_agent},
    )


def iter_pages(
    seed: str,
    *,
    max_depth: int,
    max_pages: int,
    timeout: float,
    user_agent: str,
) -> Iterator[dict[str, Any]]:
    """Recorre en anchura hasta `max_pages`, sin salir del dominio semilla."""
    if max_depth < 0:
        raise ValueError("max_depth debe ser >= 0")
    if max_pages < 0:
        raise ValueError("max_pages debe ser >= 0")

    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(seed, 0)])
    produced = 0

    with _make_client(timeout=timeout, user_agent=user_agent) as client:
        while queue and produced < max_pages:
            current, depth = queue.popleft()
            if current in visited or depth > max_depth:
                continue
            visited.add(current)
            try:
                response = client.get(current)
                response.raise_for_status()
            except Exception as exc:  # noqa: BLE001 - una página no debe abortar el rastreo
                produced += 1
                yield {
                    "url": current,
                    "depth": depth,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "text": "",
                    "links": [],
                }
                continue

            text, links = extract_text_and_links(current, response.text)
            produced += 1
            yield {
                "url": current,
                "depth": depth,
                "status": "ok",
                "text": text,
                "links": links,
            }

            if depth < max_depth:
                for link in links:
                    if link not in visited and same_domain(seed, link):
                        queue.append((link, depth + 1))
