"""Structured SQLite-backed memory system with hybrid semantic+keyword search and episodic history."""

from __future__ import annotations

import logging
import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from friday.brain.embeddings import Embedder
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

MEMORY_TYPES: tuple[str, ...] = ("semantic", "preference", "fact", "working")

_SENSITIVE_PATTERN = re.compile(
    r"\b(password|passcode|pin|secret|api[_\s-]?key|token|credit[_\s-]?card|"
    r"debit[_\s-]?card|cvv|aadhaar|pan[_\s-]?card|ssn|bank|salary|medical|diagnosis)\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "what", "when", "where", "which",
        "who", "how", "did", "does", "are", "was", "were", "have", "has", "had",
        "you", "your", "about", "from", "into", "tell", "told", "remember", "please",
    }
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
    importance: float = 0.5
    access_count: int = 0
    memory_type: str = "semantic"


@dataclass(frozen=True)
class EpisodeRecord:
    """Single persisted conversational turn (episodic memory across restarts)."""

    id: int
    session_id: str
    role: str
    content: str
    intent: str
    provider: str
    tools_used: str
    created_at: str


def is_potentially_sensitive(key: str, value: str) -> bool:
    """Heuristically detect whether a memory key or value looks sensitive."""
    return bool(_SENSITIVE_PATTERN.search(f"{key} {value}"))


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if tok and tok not in _STOPWORDS]


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _auto_importance(key: str, value: str, category: str) -> float:
    score = 0.5
    if category in ("preferences", "personal", "goals", "decisions", "projects"):
        score += 0.2
    if len(value) > 40:
        score += 0.1
    if any(word in key.lower() for word in ("name", "study", "subject", "exam", "project", "goal", "deadline", "prefer")):
        score += 0.15
    return round(min(1.0, max(0.1, score)), 2)


class MemoryStore:
    """Persistent SQLite store for semantic memories, hybrid retrieval, consolidation, and episodic turns."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        legacy_json_path: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.enabled = enabled
        # Optional: set to an Embedder to match by meaning as well as by wording.
        self.embedder: Embedder | None = None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        if legacy_json_path is not None and legacy_json_path.exists():
            self.migrate_legacy_json(legacy_json_path)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            # WAL lets the UI read while the scheduler or a chat turn writes.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    sensitive INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.5,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed TEXT,
                    memory_type TEXT NOT NULL DEFAULT 'semantic'
                )
                """
            )
            # Safe in-place migration for existing databases
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            migrations = {
                "importance": "ALTER TABLE memories ADD COLUMN importance REAL NOT NULL DEFAULT 0.5",
                "access_count": "ALTER TABLE memories ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0",
                "last_accessed": "ALTER TABLE memories ADD COLUMN last_accessed TEXT",
                "memory_type": "ALTER TABLE memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'semantic'",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    conn.execute(ddl)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    tools_used TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_created ON episodes(created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id)")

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
        importance: float | None = None,
        memory_type: str = "semantic",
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
        clean_type = memory_type.strip().lower() if memory_type.strip().lower() in MEMORY_TYPES else "semantic"
        is_sensitive = is_potentially_sensitive(clean_key, clean_value) if sensitive is None else bool(sensitive)

        if is_sensitive and not allow_sensitive:
            raise PermissionError(
                f"Memory '{clean_key}' appears to contain sensitive information and requires explicit confirmation."
            )

        imp = _auto_importance(clean_key, clean_value, clean_category) if importance is None else max(0.0, min(1.0, float(importance)))
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, value, category, sensitive, created_at, updated_at, importance, access_count, last_accessed, memory_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    sensitive = excluded.sensitive,
                    updated_at = excluded.updated_at,
                    importance = MAX(memories.importance, excluded.importance),
                    memory_type = excluded.memory_type
                """,
                (clean_key, clean_value, clean_category, int(is_sensitive), now, now, imp, now, clean_type),
            )
            row = conn.execute("SELECT * FROM memories WHERE key = ?", (clean_key,)).fetchone()
        return self._row_to_record(row)

    def get(self, key: str, bump_access: bool = False) -> MemoryRecord | None:
        """Fetch one memory record by exact key (case-insensitive)."""
        clean_key = key.strip().lower()
        if not clean_key:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE key = ?", (clean_key,)).fetchone()
            if row is not None and bump_access:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                    (now, row["id"]),
                )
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

    def find_similar(self, text: str, threshold: float = 0.72, limit: int = 5) -> list[MemoryRecord]:
        """Detect near-duplicate memories using char-trigram cosine similarity."""
        target = _char_ngrams(text)
        if not target:
            return []
        matches: list[tuple[float, MemoryRecord]] = []
        for rec in self.list_all(limit=500):
            sim = max(
                _cosine_counter(target, _char_ngrams(rec.value)),
                _cosine_counter(target, _char_ngrams(f"{rec.key} {rec.value}")),
            )
            if sim >= threshold:
                matches.append((sim, rec))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [rec for _, rec in matches[:limit]]

    def consolidate(self) -> dict[str, int]:
        """Remove exact duplicate values under redundant keys, keeping highest-importance/newest record."""
        records = self.list_all(limit=1000)
        seen_values: dict[tuple[str, str], MemoryRecord] = {}
        removed = 0
        for rec in sorted(records, key=lambda r: (r.importance, r.updated_at), reverse=True):
            sig = (rec.category, re.sub(r"\s+", " ", rec.value.strip().lower()))
            if sig in seen_values:
                if self.delete(rec.key):
                    removed += 1
            else:
                seen_values[sig] = rec
        return {"scanned": len(records), "removed_duplicates": removed, "remaining": len(records) - removed}

    def _meaning_scores(self, query: str, records: list[MemoryRecord]) -> dict[int, float]:
        """Embedding similarity per record id. Sensitive records are never embedded."""
        if self.embedder is None or not self.embedder.usable:
            return {}
        safe = [r for r in records if not r.sensitive]
        scores = self.embedder.similarities(query, [f"{r.key}: {r.value}" for r in safe])
        return {r.id: s for r, s in zip(safe, scores or []) if s is not None}

    def search(self, query: str, limit: int = 10, include_sensitive: bool = True) -> list[MemoryRecord]:
        """Hybrid keyword + char-ngram semantic similarity search with importance and recency weighting."""
        clean_query = query.strip().lower()
        if not clean_query:
            items = self.list_all(limit=limit)
            return [r for r in items if include_sensitive or not r.sensitive]

        tokens = _tokenize(clean_query)
        raw_tokens = [t for t in re.findall(r"[a-z0-9_]+", clean_query) if t]
        query_ngrams = _char_ngrams(clean_query)
        all_records = self.list_all(limit=500)
        now = datetime.now(timezone.utc)
        scored: list[tuple[float, MemoryRecord]] = []

        meaning = self._meaning_scores(query, all_records)

        for rec in all_records:
            if not include_sensitive and rec.sensitive:
                continue
            key_l = rec.key.lower()
            val_l = rec.value.lower()
            score = 0.0

            if clean_query == key_l:
                score += 10.0
            elif clean_query in key_l:
                score += 5.5
            if clean_query in val_l:
                score += 4.0

            for tok in tokens or raw_tokens:
                if tok in key_l:
                    score += 2.5
                if tok in val_l:
                    score += 1.6
                if tok == rec.category:
                    score += 1.0

            # Local char-trigram cosine similarity handles typos & partial phrasing offline
            sem_sim = _cosine_counter(query_ngrams, _char_ngrams(f"{key_l} {val_l} {rec.category}"))
            if sem_sim >= 0.12:
                score += sem_sim * 5.0
            score += max(0.0, meaning.get(rec.id, 0.0) - 0.5) * 16.0

            if score > 0:
                # Importance boost + gentle recency boost
                score += rec.importance * 1.2
                try:
                    age_days = max(0.0, (now - datetime.fromisoformat(rec.updated_at)).total_seconds() / 86400.0)
                    score += max(0.0, 0.6 - min(age_days / 60.0, 0.6))
                except ValueError:
                    pass
                scored.append((score, rec))

        scored.sort(key=lambda item: (item[0], item[1].importance, item[1].updated_at), reverse=True)
        return [rec for _, rec in scored[:limit]]

    def retrieve_context(self, query: str, limit: int = 8) -> dict[str, str]:
        """Select only the most relevant + highest-importance non-sensitive memories for LLM prompting."""
        if not self.enabled:
            return {}
        selected: dict[str, str] = {}
        # 1. Relevant matches for current user query
        for rec in self.search(query, limit=limit, include_sensitive=False):
            selected[rec.key] = rec.value
        # 2. Fill remaining small slots with highest-importance core memories (e.g. subjects, preferences)
        if len(selected) < limit:
            all_recs = self.list_all(limit=100)
            core = sorted(
                (r for r in all_recs if not r.sensitive and r.key not in selected),
                key=lambda r: (r.importance, r.updated_at),
                reverse=True,
            )
            for rec in core[: limit - len(selected)]:
                selected[rec.key] = rec.value
        return selected

    def as_dict(self, limit: int = 50, include_sensitive: bool = False) -> dict[str, str]:
        """Return memories as a flat dictionary suitable for prompt context."""
        records = self.list_all(limit=limit)
        return {
            rec.key: rec.value
            for rec in records
            if include_sensitive or not rec.sensitive
        }

    # --- Episodic conversation memory (persisted across restarts) ---

    def record_episode(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = "",
        provider: str = "",
        tools_used: tuple[str, ...] | list[str] = (),
    ) -> EpisodeRecord | None:
        """Persist one user/assistant turn in episodic memory."""
        if not self.enabled:
            return None
        clean_content = content.strip()
        if not clean_content:
            return None
        # Do not silently persist obvious credentials in episodic history
        if _SENSITIVE_PATTERN.search(clean_content) and role == "user":
            clean_content = "[redacted potentially sensitive message]"
        now = datetime.now(timezone.utc).isoformat()
        tools_str = ",".join(tools_used) if tools_used else ""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes (session_id, role, content, intent, provider, tools_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, clean_content[:2500], intent, provider, tools_str, now),
            )
            row = conn.execute("SELECT * FROM episodes WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._row_to_episode(row) if row is not None else None

    def get_recent_episodes(self, limit: int = 12, exclude_session_id: str | None = None) -> list[EpisodeRecord]:
        """Fetch most recent persisted conversation turns (optionally from prior sessions)."""
        with self._connect() as conn:
            if exclude_session_id:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE session_id != ? ORDER BY id DESC LIMIT ?",
                    (exclude_session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_episode(r) for r in reversed(rows)]

    def search_episodes(self, query: str, days: int | None = None, limit: int = 8) -> list[EpisodeRecord]:
        """Search past conversation episodes by keyword + char-ngram similarity and optional time window."""
        cutoff_iso: str | None = None
        if days is not None and days > 0:
            cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        with self._connect() as conn:
            if cutoff_iso:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE created_at >= ? ORDER BY id DESC LIMIT 300",
                    (cutoff_iso,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY id DESC LIMIT 300"
                ).fetchall()

        episodes = [self._row_to_episode(r) for r in rows]
        clean_q = query.strip().lower()
        if not clean_q:
            return episodes[:limit]

        tokens = _tokenize(clean_q)
        q_ngrams = _char_ngrams(clean_q)
        scored: list[tuple[float, EpisodeRecord]] = []
        for ep in episodes:
            text_l = ep.content.lower()
            score = 0.0
            if clean_q in text_l:
                score += 4.5
            for tok in tokens:
                if tok in text_l:
                    score += 2.0
            sem = _cosine_counter(q_ngrams, _char_ngrams(text_l))
            if sem >= 0.12:
                score += sem * 4.0
            if score > 0:
                scored.append((score, ep))

        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [ep for _, ep in scored[:limit]]

    def stats(self) -> dict[str, Any]:
        """Return safe summary counts for UI/diagnostics."""
        with self._connect() as conn:
            mem_count = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            ep_count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM memories GROUP BY category"
            ).fetchall()
        return {
            "enabled": self.enabled,
            "memory_count": mem_count,
            "episode_count": ep_count,
            "categories": {str(r["category"]): int(r["cnt"]) for r in cat_rows},
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        keys = row.keys()
        return MemoryRecord(
            id=int(row["id"]),
            key=str(row["key"]),
            value=str(row["value"]),
            category=str(row["category"]),
            sensitive=bool(row["sensitive"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            importance=float(row["importance"]) if "importance" in keys and row["importance"] is not None else 0.5,
            access_count=int(row["access_count"]) if "access_count" in keys and row["access_count"] is not None else 0,
            memory_type=str(row["memory_type"]) if "memory_type" in keys and row["memory_type"] else "semantic",
        )

    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> EpisodeRecord:
        return EpisodeRecord(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            intent=str(row["intent"]),
            provider=str(row["provider"]),
            tools_used=str(row["tools_used"]),
            created_at=str(row["created_at"]),
        )
