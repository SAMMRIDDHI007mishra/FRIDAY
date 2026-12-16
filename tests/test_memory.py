"""Regression tests for persistent JSON memory reliability."""

from pathlib import Path

import pytest

from memory import forget, load_memory, recall, remember


def test_remember_recall_and_forget_round_trip(tmp_path: Path) -> None:
    memory_file = tmp_path / "memory.json"

    remember("favorite color", "blue", memory_path=memory_file)
    assert recall("favorite color", memory_path=memory_file) == "blue"

    assert forget("favorite color", memory_path=memory_file) is True
    assert recall("favorite color", memory_path=memory_file) is None
    assert forget("favorite color", memory_path=memory_file) is False


def test_remember_rejects_empty_key(tmp_path: Path) -> None:
    memory_file = tmp_path / "memory.json"

    with pytest.raises(ValueError, match="empty"):
        remember("   ", "value", memory_path=memory_file)


def test_corrupt_memory_file_is_backed_up_before_recovery(tmp_path: Path) -> None:
    memory_file = tmp_path / "memory.json"
    corrupt_payload = "{corrupted json"
    memory_file.write_text(corrupt_payload, encoding="utf-8")

    loaded = load_memory(memory_file)

    assert loaded == {}
    backup_file = tmp_path / "memory.json.corrupt"
    assert backup_file.exists()
    assert backup_file.read_text(encoding="utf-8") == corrupt_payload
