"""Optional meaning-based similarity using a local (Ollama) or opted-in cloud (Gemini) embedding model."""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import httpx
import numpy as np

logger = logging.getLogger(__name__)

_RETRY_AFTER_S = 300.0
_BATCH = 32


class Embedder:
    """Embeds text with an on-disk vector cache. Every method degrades to 'unavailable', never raises.

    Mode comes from FRIDAY_EMBEDDINGS: 'auto' (local Ollama only), 'ollama', 'gemini' or 'off'.
    Gemini must be chosen explicitly because it sends memories and documents to Google.
    """

    def __init__(self, db_path: Path, mode: str | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.mode = (mode or os.getenv("FRIDAY_EMBEDDINGS", "auto")).strip().lower()
        self.backend = "gemini" if self.mode == "gemini" else "ollama"
        default_model = "gemini-embedding-001" if self.backend == "gemini" else "nomic-embed-text"
        self.model = os.getenv("FRIDAY_EMBEDDING_MODEL", "").strip() or default_model
        self.is_local = self.backend == "ollama"
        self._db_path = Path(db_path)
        self._transport = transport
        self._disabled_until = 0.0
        self._lock = threading.Lock()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (hash TEXT, model TEXT, vector BLOB, PRIMARY KEY (hash, model))"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), timeout=10.0)

    @property
    def usable(self) -> bool:
        return self.mode != "off" and time.monotonic() >= self._disabled_until

    def _request(self, texts: list[str], timeout: float) -> list[list[float]]:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=0.5 if self.is_local else 3.0), transport=self._transport) as client:
            if self.is_local:
                base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
                resp = client.post(f"{base}/api/embed", json={"model": self.model, "input": texts})
                resp.raise_for_status()
                return resp.json()["embeddings"]
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not configured")
            name = f"models/{self.model}"
            resp = client.post(
                f"https://generativelanguage.googleapis.com/v1beta/{name}:batchEmbedContents",
                headers={"x-goog-api-key": key},
                json={"requests": [{"model": name, "content": {"parts": [{"text": t}]}} for t in texts]},
            )
            resp.raise_for_status()
            return [item["values"] for item in resp.json()["embeddings"]]

    def embed(self, texts: list[str], *, max_new: int = 64, timeout: float = 4.0) -> list[np.ndarray | None]:
        """Return unit vectors (None where unavailable). At most max_new texts are computed per call."""
        if not texts or not self.usable:
            return [None] * len(texts)
        hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        found: dict[str, np.ndarray] = {}
        with closing(self._connect()) as conn:
            unique = list(dict.fromkeys(hashes))
            for start in range(0, len(unique), 500):
                part = unique[start : start + 500]
                marks = ",".join("?" * len(part))
                for digest, blob in conn.execute(
                    f"SELECT hash, vector FROM embeddings WHERE model = ? AND hash IN ({marks})", (self.model, *part)
                ):
                    found[digest] = np.frombuffer(blob, dtype=np.float32)

        missing = list({h: t for h, t in zip(hashes, texts) if h not in found}.items())[:max_new]
        with self._lock:
            for start in range(0, len(missing), _BATCH):
                batch = missing[start : start + _BATCH]
                try:
                    vectors = self._request([t for _, t in batch], timeout)
                    if len(vectors) != len(batch):
                        raise RuntimeError("embedding count mismatch")
                except Exception as exc:  # noqa: BLE001 - optional feature; callers fall back to keywords
                    logger.info("Embeddings unavailable (%s); using keyword search.", type(exc).__name__)
                    self._disabled_until = time.monotonic() + _RETRY_AFTER_S
                    break
                rows = []
                for (digest, _), raw in zip(batch, vectors):
                    vec = np.asarray(raw, dtype=np.float32)
                    vec = vec / (float(np.linalg.norm(vec)) or 1.0)
                    found[digest] = vec
                    rows.append((digest, self.model, vec.tobytes()))
                with closing(self._connect()) as conn, conn:
                    conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)", rows)
        return [found.get(h) for h in hashes]

    def similarities(self, query: str, texts: list[str]) -> list[float | None] | None:
        """Cosine similarity of query to each text, or None when embeddings are unavailable."""
        if not texts:
            return None
        head = self.embed([query])[0]
        if head is None:
            return None
        return [
            float(head @ vec) if vec is not None and vec.shape == head.shape else None for vec in self.embed(texts)
        ]
