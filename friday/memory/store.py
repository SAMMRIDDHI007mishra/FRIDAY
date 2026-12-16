"""Structured SQLite-backed memory system for FRIDAY."""

from __future__ import annotations

import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from memory import load_memory as load_legacy_json_memory

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("friday_memory.db")

MEMORY_CATEGORIES: tuple[str, ...] = (
    "preferences",
    "personal",
    "projects",
    "goals",
    "decisions",
    "interactions",
    "tasks",
    "workflows",
    "general",
)

_SENSITIVE_PATTERN = re.compile(
    r"\b(password|passcode|pin|secret|api[_\s-]?key|token|credit[_\s-]?card|"
    r"debit[_\s-]?card|cvv|aadhaar|pan[_\s-]?card|ssn|bank|salary|medical|diagnosis)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryRecord:
    """Single structured long-term memory entry."""

    id: int
    key: str
    value: str
    category: str
    sensitive: bool
    created_at: str
    updated_at: str


def is_potentially_sensitive(key: str, value: str) -> bool:
    """Heuristically detect whether a memory key or value looks sensitive."""
    return bool(_SENSITIVE_PATTERN.search(f"{key} {value}"))


class MemoryStore:
    """Persistent, searchable SQLite memory store with duplicate prevention and legacy migration."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        legacy_json_path: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.enabled = enabled
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        if legacy_json_path is not None and legacy_json_path.exists():
            self.migrate_legacy_json(legacy_json_path)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    sensitive INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)")

    def migrate_legacy_json(self, legacy_json_path: Path) -> int:
        """Import entries from legacy memory.json if not already present in SQLite."""
        legacy = load_legacy_json_memory(legacy_json_path)
        imported = 0
        for key, value in legacy.items():
            normalized_key = key.strip().lower()
            if not normalized_key or self.get(normalized_key) is not None:
                continue
            self.upsert(
                key=normalized_key,
                value=value,
                category="general",
                allow_sensitive=True,
            )
            imported += 1
        if imported:
            logger.info("Migrated %d legacy memories from %s", imported, legacy_json_path)
        return imported

    def upsert(
        self,
        key: str,
        value: str,
        category: str = "general",
        sensitive: bool | None = None,
        allow_sensitive: bool = False,
    ) -> MemoryRecord:
        """Insert or update a memory entry while preventing duplicate keys."""
        if not self.enabled:
            raise PermissionError("Long-term memory storage is currently disabled in settings.")

        clean_key = key.strip().lower()
        clean_value = value.strip()
        if not clean_key:
            raise ValueError("Memory key cannot be empty.")
        if not clean_value:
            raise ValueError("Memory value cannot be empty.")

        clean_category = category.strip().lower() if category.strip().lower() in MEMORY_CATEGORIES else "general"
        is_sensitive = is_potentially_sensitive(clean_key, clean_value) if sensitive is None else bool(sensitive)

        if is_sensitive and not allow_sensitive:
            raise PermissionError(
                f"Memory '{clean_key}' appears to contain sensitive information and requires explicit confirmation."
            )

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, value, category, sensitive, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    sensitive = excluded.sensitive,
                    updated_at = excluded.updated_at
                """,
                (clean_key, clean_value, clean_category, int(is_sensitive), now, now),
            )
            row = conn.execute("SELECT * FROM memories WHERE key = ?", (clean_key,)).fetchone()
        return self._row_to_record(row)

    def get(self, key: str) -> MemoryRecord | None:
        """Fetch one memory record by exact key (case-insensitive)."""
        clean_key = key.strip().lower()
        if not clean_key:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE key = ?", (clean_key,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def delete(self, key: str) -> bool:
        """Delete a memory entry by key. Returns True if a row was deleted."""
        clean_key = key.strip().lower()
        if not clean_key:
            return False
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (clean_key,))
            return cur.rowcount > 0

    def list_all(self, category: str | None = None, limit: int = 50) -> list[MemoryRecord]:
        """List stored memories, optionally filtered by category."""
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                    (category.strip().lower(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def search(self, query: str, limit: int = 10) -> list[MemoryRecord]:
        """Search memories by relevance across key, value, and category."""
        clean_query = query.strip().lower()
        if not clean_query:
            return self.list_all(limit=limit)

        tokens = [tok for tok in re.findall(r"[a-z0-9_]+", clean_query) if tok]
        all_records = self.list_all(limit=500)
        scored: list[tuple[float, MemoryRecord]] = []

        for rec in all_records:
            haystack = f"{rec.key} {rec.value} {rec.category}".lower()
            score = 0.0
            if clean_query == rec.key:
                score += 10.0
            elif clean_query in rec.key:
                score += 6.0
            if clean_query in rec.value.lower():
                score += 4.0
            for tok in tokens:
                if tok in rec.key:
                    score += 2.5
                if tok in rec.value.lower():
                    score += 1.5
                if tok == rec.category:
                    score += 1.0
            if score > 0:
                scored.append((score, rec))

        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [rec for _, rec in scored[:limit]]

    def as_dict(self, limit: int = 50, include_sensitive: bool = False) -> dict[str, str]:
        """Return memories as a flat dictionary suitable for prompt context."""
        records = self.list_all(limit=limit)
        return {
            rec.key: rec.value
            for rec in records
            if include_sensitive or not rec.sensitive
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=int(row["id"]),
            key=str(row["key"]),
            value=str(row["value"]),
            category=str(row["category"]),
            sensitive=bool(row["sensitive"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
