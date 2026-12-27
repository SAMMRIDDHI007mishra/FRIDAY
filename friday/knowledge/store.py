"""Local document index: extract, chunk, and search the user's own files with page references."""

from __future__ import annotations

import io
import logging
import re
import sqlite3
import threading
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader

from friday.brain.embeddings import Embedder

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = frozenset(
    {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".rst", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h",
     ".html", ".css", ".sql", ".yaml", ".yml", ".toml", ".ino"}
)
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx"}
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PAGES = 600
MAX_CHARS = 3_000_000
CHUNK_CHARS = 1100
CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class DocumentRecord:
    id: int
    name: str
    path: str
    size: int
    chunks: int
    added_at: str


@dataclass(frozen=True)
class Passage:
    document_id: int
    document: str
    page: int | None
    text: str

    @property
    def citation(self) -> str:
        return f"{self.document}, page {self.page}" if self.page else self.document


def _read_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > 50 * 1024 * 1024:
            raise ValueError("This Word document is too large.")
        xml = archive.read(info)
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise ValueError("This Word document has an unsupported format.")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    root = ElementTree.fromstring(xml)
    return "\n".join("".join(t.text or "" for t in p.iter(f"{ns}t")) for p in root.iter(f"{ns}p"))


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return (page number, text) pairs. Raises ValueError with a user-facing reason."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"'{suffix or name}' files are not supported. Use PDF, Word, text, Markdown, CSV or code files.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Files can be at most 25 MB.")
    try:
        if suffix == ".pdf":
            reader = PdfReader(io.BytesIO(data))
            pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages[:MAX_PAGES], 1)]
        elif suffix == ".docx":
            pages = [(None, _read_docx(data))]
        else:
            pages = [(None, data.decode("utf-8-sig", errors="replace"))]
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed or encrypted files
        raise ValueError(f"'{name}' could not be read. It may be damaged or password-protected.") from exc
    if not any(text.strip() for _, text in pages):
        raise ValueError(f"No readable text found in '{name}'. Scanned pages need text recognition first.")
    return pages


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping passages, preferring paragraph and sentence boundaries."""
    clean = re.sub(r"[ \t]+", " ", text).strip()
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + CHUNK_CHARS)
        if end < len(clean):
            window = clean[start + CHUNK_CHARS // 2 : end]
            for mark in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(mark)
                if pos >= 0:
                    end = start + CHUNK_CHARS // 2 + pos + len(mark)
                    break
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


class DocumentIndex:
    """SQLite FTS5 (BM25) index, fused with embedding similarity when an embedder is available."""

    def __init__(self, db_path: Path, embedder: Embedder | None = None) -> None:
        self.db_path = Path(db_path)
        self.upload_dir = self.db_path.resolve().parent / "documents"
        self.embedder = embedder
        self._write_lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
                "path TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, chunks INTEGER NOT NULL, added_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks USING fts5("
                "text, document_id UNINDEXED, page UNINDEXED, tokenize='porter unicode61')"
            )

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def add_upload(self, filename: str, data: bytes) -> DocumentRecord:
        """Store an uploaded file in the private documents folder and index it."""
        name = re.sub(r"[^\w .()\-]", "_", Path(filename.replace("\\", "/")).name).strip(" .")[-120:]
        if not name:
            raise ValueError("The file needs a name.")
        pages = extract_pages(name, data)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        target = self.upload_dir / name
        target.write_bytes(data)
        return self._index(name, target, len(data), pages)

    def add_file(self, path: Path) -> DocumentRecord:
        """Index a file in place. The caller must already have checked that the path is permitted."""
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("Files can be at most 25 MB.")
        data = path.read_bytes()
        return self._index(path.name, path, len(data), extract_pages(path.name, data))

    def _index(self, name: str, path: Path, size: int, pages: list[tuple[int | None, str]]) -> DocumentRecord:
        chunks: list[tuple[str, int | None]] = []
        used = 0
        for page, text in pages:
            text = text[: max(0, MAX_CHARS - used)]
            used += len(text)
            chunks.extend((piece, page) for piece in chunk_text(text))
        now = datetime.now(timezone.utc).isoformat()
        with self._write_lock, self._connect() as conn:
            old = conn.execute("SELECT id FROM documents WHERE path = ?", (str(path),)).fetchone()
            if old is not None:
                self._delete_rows(conn, old["id"])
            cur = conn.execute(
                "INSERT INTO documents (name, path, size, chunks, added_at) VALUES (?, ?, ?, ?, ?)",
                (name, str(path), size, len(chunks), now),
            )
            conn.executemany(
                "INSERT INTO document_chunks (text, document_id, page) VALUES (?, ?, ?)",
                [(text, cur.lastrowid, page) for text, page in chunks],
            )
        if self.embedder is not None and self.embedder.usable:
            texts = [text for text, _ in chunks]
            threading.Thread(
                target=self.embedder.embed, args=(texts,), kwargs={"max_new": len(texts), "timeout": 60.0}, daemon=True
            ).start()
        return DocumentRecord(int(cur.lastrowid), name, str(path), size, len(chunks), now)

    @staticmethod
    def _delete_rows(conn: sqlite3.Connection, document_id: int) -> None:
        conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY added_at DESC").fetchall()
        return [DocumentRecord(r["id"], r["name"], r["path"], r["size"], r["chunks"], r["added_at"]) for r in rows]

    def remove(self, document_id: int) -> bool:
        """Forget a document. Deletes the stored copy only if FRIDAY made it (an upload)."""
        with self._write_lock, self._connect() as conn:
            row = conn.execute("SELECT path FROM documents WHERE id = ?", (document_id,)).fetchone()
            if row is None:
                return False
            self._delete_rows(conn, document_id)
        path = Path(row["path"])
        if path.parent == self.upload_dir:
            path.unlink(missing_ok=True)
        return True

    def search(self, query: str, limit: int = 6) -> list[Passage]:
        """Rank passages by keywords and, when available, by meaning (reciprocal rank fusion)."""
        terms = list(dict.fromkeys(re.findall(r"\w+", query.lower())))[:24]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        with self._connect() as conn:
            keyword_ids = [
                r["rowid"]
                for r in conn.execute(
                    "SELECT rowid FROM document_chunks WHERE document_chunks MATCH ? ORDER BY bm25(document_chunks) LIMIT 40",
                    (match,),
                )
            ]
            meaning_ids: list[int] = []
            if self.embedder is not None and self.embedder.usable:
                rows = conn.execute("SELECT rowid, text FROM document_chunks LIMIT 8000").fetchall()
                scores = self.embedder.similarities(query, [r["text"] for r in rows])
                if scores is not None:
                    ranked = sorted(
                        ((s, r["rowid"]) for s, r in zip(scores, rows) if s is not None and s > 0.35), reverse=True
                    )
                    meaning_ids = [rowid for _, rowid in ranked[:40]]
            fused: dict[int, float] = {}
            for ids in (keyword_ids, meaning_ids):
                for rank, rowid in enumerate(ids):
                    fused[rowid] = fused.get(rowid, 0.0) + 1.0 / (30 + rank)
            best = sorted(fused, key=fused.__getitem__, reverse=True)[: max(1, min(limit, 12))]
            passages: list[Passage] = []
            for rowid in best:
                row = conn.execute(
                    "SELECT c.text, c.page, d.id, d.name FROM document_chunks c "
                    "JOIN documents d ON d.id = c.document_id WHERE c.rowid = ?",
                    (rowid,),
                ).fetchone()
                if row is not None:
                    passages.append(Passage(row["id"], row["name"], row["page"], row["text"]))
        return passages
