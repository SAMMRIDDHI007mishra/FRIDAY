"""Persistent JSON key-value memory store for FRIDAY."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

MEMORY_FILE = Path("memory.json")


def _backup_corrupt_file(memory_path: Path) -> None:
    """Preserve an unreadable memory file before returning an empty store."""
    backup_path = memory_path.with_name(f"{memory_path.name}.corrupt")
    try:
        shutil.copy2(memory_path, backup_path)
        logger.warning("Backed up corrupted memory file to %s", backup_path)
    except OSError as exc:
        logger.warning("Could not back up corrupted memory file %s: %s", memory_path, exc)


def load_memory(memory_path: Path = MEMORY_FILE) -> dict[str, str]:
    """Load persisted key-value memories from disk safely."""
    if not memory_path.exists():
        return {}

    try:
        with open(memory_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read memory file %s: %s", memory_path, exc)
        _backup_corrupt_file(memory_path)
        return {}

    if not isinstance(data, dict):
        logger.warning("Memory file %s does not contain a JSON object.", memory_path)
        _backup_corrupt_file(memory_path)
        return {}

    return {str(k): str(v) for k, v in data.items()}


def save_memory(memory: dict[str, str], memory_path: Path = MEMORY_FILE) -> None:
    """Atomically write the memory dictionary to disk."""
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = memory_path.with_name(f"{memory_path.name}.tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(memory, file, indent=4, ensure_ascii=False)
    os.replace(temp_path, memory_path)


def remember(key: str, value: str, memory_path: Path = MEMORY_FILE) -> None:
    """Store or update a memory entry."""
    normalized_key = key.strip()
    if not normalized_key:
        raise ValueError("Memory key cannot be empty.")

    memory = load_memory(memory_path)
    memory[normalized_key] = value.strip()
    save_memory(memory, memory_path)


def recall(key: str, memory_path: Path = MEMORY_FILE) -> str | None:
    """Retrieve a memory value by key, or None if not found."""
    normalized_key = key.strip()
    if not normalized_key:
        return None

    memory = load_memory(memory_path)
    return memory.get(normalized_key)


def forget(key: str, memory_path: Path = MEMORY_FILE) -> bool:
    """Delete a memory entry by key. Returns True if an entry was removed."""
    normalized_key = key.strip()
    if not normalized_key:
        return False

    memory = load_memory(memory_path)
    if normalized_key in memory:
        del memory[normalized_key]
        save_memory(memory, memory_path)
        return True
    return False
