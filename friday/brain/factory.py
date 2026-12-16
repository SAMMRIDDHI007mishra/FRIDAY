"""Provider factory for selecting FRIDAY's configured AI brain backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from friday.brain.base import LLMProvider
from friday.brain.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from friday.brain.ollama_provider import DEFAULT_OLLAMA_MODEL, OllamaProvider

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_env() -> None:
    """Load the project's .env file safely without overwriting explicit environment variables."""
    env_file = _PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)


def create_provider(config: dict[str, Any] | None = None) -> LLMProvider | None:
    """Create the configured LLMProvider if available, otherwise return None for rule fallback."""
    load_project_env()
    cfg = config or {}
    preferred = str(
        os.getenv("FRIDAY_LLM_PROVIDER", cfg.get("llm_provider", "auto"))
    ).strip().lower()

    gemini_model = str(os.getenv("GEMINI_MODEL", cfg.get("gemini_model", DEFAULT_GEMINI_MODEL)))
    ollama_model = str(os.getenv("OLLAMA_MODEL", cfg.get("ollama_model", DEFAULT_OLLAMA_MODEL)))

    if preferred in ("none", "offline"):
        return None

    if preferred == "gemini":
        provider = GeminiProvider(model=gemini_model)
        return provider if provider.is_available() else None

    if preferred == "ollama":
        provider = OllamaProvider(model=ollama_model)
        return provider if provider.is_available() else None

    # Auto selection: prefer Gemini if API key is configured, otherwise local Ollama if running.
    gemini = GeminiProvider(model=gemini_model)
    if gemini.is_available():
        return gemini

    ollama = OllamaProvider(model=ollama_model)
    if ollama.is_available():
        return ollama

    return None
