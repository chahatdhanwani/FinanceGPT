"""SQLite persistence layer and dataset manifest manager for FinSight.

Stores:
1. TTL cache entries (`api_cache`) to minimize repeated yfinance/network calls.
2. Conversation sessions & messages (`sessions`, `messages`) for multi-turn memory.
3. Structured execution traces (`execution_traces`) for observability and evaluation.
4. Atomic read/write helpers for `data/dataset_manifest.json`.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_api_cache_namespace ON api_cache(namespace);
CREATE INDEX IF NOT EXISTS idx_api_cache_expires_at ON api_cache(expires_at);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    last_tickers_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS execution_traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT,
    user_query TEXT NOT NULL,
    tools_invoked_json TEXT NOT NULL,
    verification_status_json TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0,
    model_name TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    created_at TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStore:
    """Lightweight SQLite store for caching, sessions, and traces."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # TTL Cache
    # ------------------------------------------------------------------
    def cache_get(self, cache_key: str) -> Optional[Any]:
        """Return cached JSON value if present and not expired."""
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM api_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now:
                conn.execute("DELETE FROM api_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["payload_json"])

    def cache_set(
        self,
        cache_key: str,
        namespace: str,
        payload: Any,
        ttl_seconds: int,
    ) -> None:
        """Persist a JSON-serializable payload with a TTL in seconds."""
        now = time.time()
        expires_at = now + max(1, int(ttl_seconds))
        serialized = json.dumps(payload, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, namespace, payload_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    namespace = excluded.namespace,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, namespace, serialized, now, expires_at),
            )

    def cache_stats(self) -> Dict[str, Any]:
        """Return basic cache entry counts by namespace."""
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT namespace, COUNT(*) AS cnt
                FROM api_cache
                WHERE expires_at >= ?
                GROUP BY namespace
                """,
                (now,),
            ).fetchall()
        return {row["namespace"]: row["cnt"] for row in rows}

    # ------------------------------------------------------------------
    # Sessions & Conversation History
    # ------------------------------------------------------------------
    def create_session(self, title: str = "New Research Session", session_id: Optional[str] = None) -> Dict[str, Any]:
        sid = session_id or str(uuid.uuid4())
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, title, last_tickers_json, summary, created_at, updated_at)
                VALUES (?, ?, '[]', '', ?, ?)
                """,
                (sid, title[:120], now, now),
            )
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        return self._session_row_to_dict(row)

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return self._session_row_to_dict(row) if row else None

    def list_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._session_row_to_dict(r) for r in rows]

    def update_session_context(
        self,
        session_id: str,
        last_tickers: Optional[List[str]] = None,
        summary: Optional[str] = None,
        title: Optional[str] = None,
    ) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if not row:
                return
            new_tickers = json.dumps(last_tickers) if last_tickers is not None else row["last_tickers_json"]
            new_summary = summary if summary is not None else row["summary"]
            new_title = title[:120] if title is not None else row["title"]
            conn.execute(
                """
                UPDATE sessions
                SET last_tickers_json = ?, summary = ?, title = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (new_tickers, new_summary, new_title, now, session_id),
            )

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = _utc_now_iso()
        meta_json = json.dumps(metadata or {}, default=str)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, meta_json, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent `limit` messages in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, metadata_json, created_at
                FROM (
                    SELECT * FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "session_id": row["session_id"],
                "role": row["role"],
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Execution Traces
    # ------------------------------------------------------------------
    def save_trace(
        self,
        session_id: Optional[str],
        user_query: str,
        tools_invoked: List[Dict[str, Any]],
        verification_status: Dict[str, Any],
        retry_count: int,
        duration_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        model_name: str = "",
        error_message: Optional[str] = None,
    ) -> str:
        trace_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_traces (
                    trace_id, session_id, user_query, tools_invoked_json,
                    verification_status_json, retry_count, duration_ms,
                    input_tokens, output_tokens, estimated_cost_usd,
                    model_name, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    session_id,
                    user_query,
                    json.dumps(tools_invoked, default=str),
                    json.dumps(verification_status, default=str),
                    retry_count,
                    duration_ms,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    model_name,
                    error_message,
                    _utc_now_iso(),
                ),
            )
        return trace_id

    @staticmethod
    def _session_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "last_tickers": json.loads(row["last_tickers_json"]),
            "summary": row["summary"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


# ----------------------------------------------------------------------
# Dataset Manifest Helpers (data/dataset_manifest.json)
# ----------------------------------------------------------------------
def load_manifest(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load `dataset_manifest.json`, returning an empty scaffold if missing."""
    manifest_path = Path(path) if path else settings.dataset_manifest_path
    if not manifest_path.exists():
        return {
            "schema_version": "1.0",
            "updated_at": _utc_now_iso(),
            "entries": [],
        }
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_manifest(manifest: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """Write `dataset_manifest.json` atomically."""
    manifest_path = Path(path) if path else settings.dataset_manifest_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = _utc_now_iso()
    tmp_path = manifest_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(manifest_path)
    return manifest_path


def upsert_manifest_entry(entry: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Insert or update a dataset manifest entry keyed by `id`."""
    manifest = load_manifest(path)
    entry = dict(entry)
    entry["updated_at"] = _utc_now_iso()
    entries = manifest.get("entries", [])
    for idx, existing in enumerate(entries):
        if existing.get("id") == entry.get("id"):
            entries[idx] = entry
            break
    else:
        entries.append(entry)
    manifest["entries"] = entries
    save_manifest(manifest, path)
    return entry


def remove_manifest_entry(entry_id: str, path: Optional[Path] = None) -> bool:
    """Remove an entry keyed by `id` from `dataset_manifest.json`."""
    manifest = load_manifest(path)
    entries = manifest.get("entries", [])
    filtered = [e for e in entries if e.get("id") != entry_id]
    if len(filtered) == len(entries):
        return False
    manifest["entries"] = filtered
    save_manifest(manifest, path)
    return True
