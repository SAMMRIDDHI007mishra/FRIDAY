"""Configuration management for FRIDAY."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CONFIG_FILE = Path("config.json")

DEFAULT_CONFIG: dict[str, Any] = {
    "assistant_name": "FRIDAY",
    "user_name": "Samriddhi",
    "personality": "friendly",
}


def load_config(config_path: Path = CONFIG_FILE) -> dict[str, Any]:
    """Load configuration from JSON, merging with defaults for any missing keys."""
    merged = DEFAULT_CONFIG.copy()

    if not config_path.exists():
        return merged

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            loaded = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read config from %s: %s. Using defaults.", config_path, exc)
        return merged

    if not isinstance(loaded, dict):
        logger.warning("Config in %s is not a JSON object. Using defaults.", config_path)
        return merged

    for key, value in loaded.items():
        if key in DEFAULT_CONFIG and (not isinstance(value, str) or not value.strip()):
            continue
        merged[key] = value

    return merged


def save_config(config: dict[str, Any], config_path: Path = CONFIG_FILE) -> None:
    """Atomically write configuration to JSON using UTF-8 encoding."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = config_path.with_name(f"{config_path.name}.tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)
    os.replace(temp_path, config_path)
