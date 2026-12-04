"""Crawler BFS reutilizable por la fachada `ingestion.scrape`."""

from rag_agent_tool.ingestion.scraping.crawler import extract_text_and_links, iter_pages

__all__ = ["extract_text_and_links", "iter_pages"]
