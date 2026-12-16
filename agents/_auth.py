"""Authentication helper for agent scripts.

Reads RAG_API_KEY from environment or .env file and provides
authorized headers for API calls.
"""

import os
from pathlib import Path

# Try to load .env from project root
ENV_PATH = Path(__file__).parent.parent / ".env"
if ENV_PATH.exists():
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=ENV_PATH)


def get_api_key() -> str | None:
    """Return the RAG_API_KEY, prioritizing env var over .env."""
    return os.getenv("RAG_API_KEY")


def authorized_headers() -> dict:
    """Return dict with Authorization header if key is configured, else empty dict."""
    key = get_api_key()
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}
