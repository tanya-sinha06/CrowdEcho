"""Gemini LLM factory with automatic model fallback and API key validation."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

PRIMARY_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.5-flash-lite"
PLACEHOLDER_API_KEY = "your_api_key_here"


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or still set to a placeholder value."""


def get_llm(temperature: float = 0.2) -> Runnable:
    """Create a Gemini chat runnable with automatic flash -> flash-lite fallback."""
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(dotenv_path=project_root / ".env", override=False)
    load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing or set to placeholder 'your_api_key_here'. "
            "Set a valid key in .env or environment variables."
        )

    primary = ChatGoogleGenerativeAI(
        model=PRIMARY_MODEL,
        google_api_key=api_key,
        temperature=temperature,
    )
    fallback = ChatGoogleGenerativeAI(
        model=FALLBACK_MODEL,
        google_api_key=api_key,
        temperature=temperature,
    )
    return primary.with_fallbacks([fallback])
