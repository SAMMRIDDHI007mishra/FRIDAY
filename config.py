"""Configuration management for FRIDAY."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CONFIG_FILE = Path("config.json")

DEFAULT_CONFIG: dict[str, Any] = {
    "assistant_name": "FRIDAY",
    "user_name": "Samriddhi",
    "personality": "friendly",
}


# Preferences the UI may read and change, with their defaults.
EDITABLE_SETTINGS: dict[str, Any] = {
    **DEFAULT_CONFIG,
    "city": "",
    "calendar_url": "",
    "briefing_time": "",
    "cloud_vision_enabled": False,
}


def normalize_setting(key: str, value: Any) -> Any:
    """Return a clean value for an editable setting, or raise ValueError with a user-facing reason."""
    if key not in EDITABLE_SETTINGS:
        raise ValueError(f"Unknown setting '{key}'.")
    if isinstance(EDITABLE_SETTINGS[key], bool):
        if not isinstance(value, bool):
            raise ValueError(f"'{key}' must be true or false.")
        return value
    text = str(value if value is not None else "").strip()
    limit = 2000 if key == "calendar_url" else 80
    if len(text) > limit or any(ord(ch) < 32 for ch in text):
        raise ValueError(f"'{key}' is too long or contains invalid characters.")
    if key in DEFAULT_CONFIG and not text:
        raise ValueError(f"'{key}' cannot be empty.")
    if key == "briefing_time" and text and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", text):
        raise ValueError("Briefing time must look like 07:30.")
    if key == "calendar_url" and text:
        if text.lower().startswith("webcal://"):
            text = "https://" + text[len("webcal://") :]
        if not text.lower().startswith("https://"):
            raise ValueError("The calendar link must start with https:// or webcal://.")
    return text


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
