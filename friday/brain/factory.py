"""Provider factory for selecting and chaining FRIDAY's configured AI brain backends."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from friday.brain.base import LLMProvider
from friday.brain.failover import FailoverProvider
from friday.brain.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from friday.brain.ollama_provider import DEFAULT_OLLAMA_MODEL, OllamaProvider
from friday.brain.openai_provider import DEFAULT_OPENAI_MODEL, OpenAIProvider

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_env() -> None:
    """Load the project's .env file safely without overwriting explicit environment variables."""
    env_file = _PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)


def available_provider_names(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return metadata about all supported providers and whether each is currently usable."""
    load_project_env()
    cfg = config or {}
    gemini_model = str(os.getenv("GEMINI_MODEL", cfg.get("gemini_model", DEFAULT_GEMINI_MODEL)))
    openai_model = str(os.getenv("OPENAI_MODEL", cfg.get("openai_model", DEFAULT_OPENAI_MODEL)))
    ollama_model = str(os.getenv("OLLAMA_MODEL", cfg.get("ollama_model", DEFAULT_OLLAMA_MODEL)))

    gemini = GeminiProvider(model=gemini_model)
    openai = OpenAIProvider(model=openai_model)
    ollama = OllamaProvider(model=ollama_model)
    return [
        {"name": "gemini", "model": gemini.model, "configured": gemini.is_available()},
        {"name": "openai", "model": openai.model, "configured": openai.is_available()},
        {"name": "ollama", "model": ollama.model, "configured": ollama.is_available()},
        {"name": "offline", "model": "rules", "configured": True},
    ]


def create_provider(
    config: dict[str, Any] | None = None,
    preferred_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider | None:
    """Create the configured LLMProvider (or FailoverProvider chain in auto mode)."""
    load_project_env()
    cfg = config or {}
    preferred = str(
        preferred_override
        if preferred_override is not None
        else os.getenv("FRIDAY_LLM_PROVIDER", cfg.get("llm_provider", "auto"))
    ).strip().lower()

    gemini_model = str(
        model_override if preferred == "gemini" and model_override else os.getenv("GEMINI_MODEL", cfg.get("gemini_model", DEFAULT_GEMINI_MODEL))
    )
    openai_model = str(
        model_override if preferred == "openai" and model_override else os.getenv("OPENAI_MODEL", cfg.get("openai_model", DEFAULT_OPENAI_MODEL))
    )
    ollama_model = str(
        model_override if preferred == "ollama" and model_override else os.getenv("OLLAMA_MODEL", cfg.get("ollama_model", DEFAULT_OLLAMA_MODEL))
    )

    if preferred in ("none", "offline"):
        return None

    if preferred == "gemini":
        provider = GeminiProvider(model=gemini_model)
        return provider if provider.is_available() else None

    if preferred == "openai":
        provider = OpenAIProvider(model=openai_model)
        return provider if provider.is_available() else None

    if preferred == "ollama":
        provider = OllamaProvider(model=ollama_model)
        return provider if provider.is_available() else None

    # Auto selection: build resilient failover chain across all available configured providers.
    chain: list[LLMProvider] = []
    gemini = GeminiProvider(model=gemini_model)
    if gemini.is_available():
        chain.append(gemini)
    openai = OpenAIProvider(model=openai_model)
    if openai.is_available():
        chain.append(openai)
    ollama = OllamaProvider(model=ollama_model)
    if ollama.is_available():
        chain.append(ollama)

    if not chain:
        return None
    if len(chain) == 1:
        return chain[0]
    return FailoverProvider(chain)
