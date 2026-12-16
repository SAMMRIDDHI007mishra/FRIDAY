"""Tests for structured SQLite MemoryStore, search, sensitivity guards, and legacy migration."""

import json
from pathlib import Path

import pytest

from friday.memory import MemoryStore


def test_memory_store_upsert_duplicate_prevention_and_search(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")

    first = store.upsert("Current Project", "FRIDAY Assistant", category="projects")
    updated = store.upsert("current project", "FRIDAY v0.8", category="projects")
    store.upsert("favorite language", "Python", category="preferences")

    # Same key updates existing row instead of duplicating
    all_records = store.list_all()
    assert len(all_records) == 2
    assert first.id == updated.id
    assert updated.value == "FRIDAY v0.8"

    matches = store.search("Python")
    assert len(matches) == 1
    assert matches[0].key == "favorite language"


def test_memory_store_migrates_legacy_json_without_overwriting(tmp_path: Path) -> None:
    legacy = tmp_path / "memory.json"
    legacy.write_text(json.dumps({"favorite color": "blue"}), encoding="utf-8")

    store = MemoryStore(db_path=tmp_path / "mem.db", legacy_json_path=legacy)
    rec = store.get("favorite color")

    assert rec is not None
    assert rec.value == "blue"
    assert legacy.exists()


def test_memory_store_blocks_silent_sensitive_storage_and_disabled_mode(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")

    with pytest.raises(PermissionError, match="sensitive"):
        store.upsert("wifi password", "supersecret123")

    # Explicit confirmation allows saving while marking sensitive=True
    saved = store.upsert("wifi password", "supersecret123", allow_sensitive=True)
    assert saved.sensitive is True
    # Sensitive entries are omitted from default LLM prompt dict
    assert "wifi password" not in store.as_dict(include_sensitive=False)

    disabled_store = MemoryStore(db_path=tmp_path / "disabled.db", enabled=False)
    with pytest.raises(PermissionError, match="disabled"):
        disabled_store.upsert("hobby", "robotics")
