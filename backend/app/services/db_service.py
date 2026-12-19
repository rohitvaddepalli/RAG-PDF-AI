"""SQLite persistence and FTS5 BM25 search service."""

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from app.config import settings

_FTS5_OPERATORS = frozenset({"AND", "OR", "NOT", "NEAR"})


def _sanitize_fts_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 OR-joined token query."""
    if not query:
        return ""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    filtered = [tok for tok in dict.fromkeys(tokens) if tok not in _FTS5_OPERATORS]
    if not filtered:
        return ""
    return " OR ".join(f'"{tok}"' for tok in filtered)


def _scope_matches_document(scope_key: str, doc_id: str) -> bool:
    """
    Return True if a cache scope key includes `doc_id`.

    Examples: "__all__" matches every doc; "doc1,doc2" matches "doc1" and "doc2"
    but not "doc10".
    """
    if scope_key in ("all", "__all__", "*") or scope_key == doc_id:
        return True
    tokens = {
        tok.strip("\"'[](){}")
        for tok in re.split(r"[,;\s|]+", scope_key)
        if tok.strip("\"'[](){}")
    }
    return doc_id in tokens


def _row_to_document(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "doc_id": row["doc_id"],
        "document_id": row["doc_id"],
        "file_name": row["file_name"],
        "page_count": row["page_count"],
        "processed_pages": row["processed_pages"],
        "chunk_count": row["chunk_count"],
        "status": row["status"],
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_chunk(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "rowid": row["id"],
        "doc_id": row["doc_id"],
        "document_id": row["doc_id"],
        "file_name": row["file_name"],
        "chunk_id": row["chunk_id"],
        "page": row["page"],
        "text": row["text"],
        "char_count": row["char_count"],
        "is_deleted": row["is_deleted"],
    }


def _row_to_section_summary(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "document_id": row["doc_id"],
        "file_name": row["file_name"],
        "section_index": row["section_index"],
        "start_page": row["start_page"],
        "end_page": row["end_page"],
        "title": row["title"],
        "summary": row["summary"],
        "created_at": row["created_at"],
    }


def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
    sources_raw = row["sources_json"]
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "role": row["role"],
        "content": row["content"],
        "sources": json.loads(sources_raw) if sources_raw is not None else None,
        "created_at": row["created_at"],
    }


def _allocate_round_robin_quotas(
    doc_order: List[str],
    available_counts: Dict[str, int],
    total_limit: int,
) -> Dict[str, int]:
    """Distribute `total_limit` summary slots fairly across documents in round-robin order."""
    quotas = {doc_id: 0 for doc_id in doc_order}
    remaining = total_limit

    while remaining > 0:
        allocated_this_round = False
        for doc_id in doc_order:
            if remaining == 0:
                break
            if quotas[doc_id] < available_counts[doc_id]:
                quotas[doc_id] += 1
                remaining -= 1
                allocated_this_round = True
        if not allocated_this_round:
            break

    return quotas


def _sample_evenly(items: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """Pick `count` evenly spaced items spanning the first through last entry."""
    if count <= 0:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[0]]

    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[idx] for idx in indices]


class DatabaseService:
    """Thread-safe SQLite persistence layer with FTS5 BM25 full-text search."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self._explicit_db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._conn_path: Optional[Path] = None

    @property
    def db_path(self) -> Path:
        """Resolve the target SQLite database path."""
        return self._explicit_db_path if self._explicit_db_path is not None else Path(settings.DB_PATH)

    def _get_conn(self) -> sqlite3.Connection:
        target = self.db_path
        if self._conn is not None and self._conn_path != target:
            self._conn.close()
            self._conn = None
        if self._conn is None:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._conn = conn
            self._conn_path = target
        return self._conn

    def close(self) -> None:
        """Close the active SQLite connection if open."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
                self._conn_path = None

    def init_db(self) -> None:
        """Initialize database schema, indexes, and FTS5 virtual table."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        file_name TEXT NOT NULL,
                        page_count INTEGER NOT NULL DEFAULT 0,
                        processed_pages INTEGER NOT NULL DEFAULT 0,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'queued',
                        error_message TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        page INTEGER NOT NULL,
                        text TEXT NOT NULL,
                        char_count INTEGER NOT NULL DEFAULT 0,
                        embedding_blob BLOB,
                        is_deleted INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                    CREATE INDEX IF NOT EXISTS idx_chunks_deleted ON chunks(is_deleted);

                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);

                    CREATE TABLE IF NOT EXISTS section_summaries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id TEXT NOT NULL,
                        section_index INTEGER NOT NULL DEFAULT 0,
                        start_page INTEGER NOT NULL DEFAULT 1,
                        end_page INTEGER NOT NULL DEFAULT 1,
                        title TEXT NOT NULL DEFAULT '',
                        summary TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_section_summaries_doc_id
                        ON section_summaries(doc_id);

                    CREATE TABLE IF NOT EXISTS conversations (
                        conversation_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        document_scope TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL
                            REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        sources_json TEXT,
                        created_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_conv_id
                        ON messages(conversation_id, id);

                    CREATE TABLE IF NOT EXISTS semantic_cache (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scope_key TEXT NOT NULL,
                        query_text TEXT NOT NULL,
                        embedding_blob BLOB NOT NULL,
                        answer TEXT NOT NULL,
                        sources_json TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_cache_scope
                        ON semantic_cache(scope_key, created_at);
                    """
                )

    def create_document(
        self,
        doc_id: str,
        file_name: str,
        page_count: int = 0,
        status: str = "queued",
    ) -> None:
        """Insert a new document metadata record."""
        now = time.time()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, file_name, page_count, processed_pages,
                        chunk_count, status, error_message, created_at, updated_at
                    ) VALUES (?, ?, ?, 0, 0, ?, NULL, ?, ?)
                    """,
                    (doc_id, file_name, page_count, status, now, now),
                )

    def update_document_status(
        self,
        doc_id: str,
        status: str,
        processed_pages: Optional[int] = None,
        page_count: Optional[int] = None,
        chunk_count: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Update document processing status and optional progress metrics."""
        fields = ["status = ?", "updated_at = ?"]
        params: List[Any] = [status, time.time()]
        optional_updates = (
            ("processed_pages", processed_pages),
            ("page_count", page_count),
            ("chunk_count", chunk_count),
            ("error_message", error_message),
        )
        for column_name, value in optional_updates:
            if value is not None:
                fields.append(f"{column_name} = ?")
                params.append(value)
        params.append(doc_id)

        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    f"UPDATE documents SET {', '.join(fields)} WHERE doc_id = ?",
                    params,
                )

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single document record by ID."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return _row_to_document(row) if row is not None else None

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all persisted documents ordered newest first."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return [_row_to_document(row) for row in rows]

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document, soft-delete its chunks, and clear FTS5/cache entries."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                exists = conn.execute(
                    "SELECT 1 FROM documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                if exists is None:
                    return False

                conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)",
                    (doc_id,),
                )
                # Soft-delete chunks so rowid references stay valid until vector index compaction.
                conn.execute(
                    "UPDATE chunks SET is_deleted = 1 WHERE doc_id = ?",
                    (doc_id,),
                )
                conn.execute(
                    "DELETE FROM section_summaries WHERE doc_id = ?",
                    (doc_id,),
                )
                conn.execute(
                    "DELETE FROM documents WHERE doc_id = ?",
                    (doc_id,),
                )
                self._invalidate_cache_locked(conn, doc_id)
                return True

    def insert_chunks_batch(
        self,
        doc_id: str,
        chunks: List[Dict[str, Any]],
    ) -> List[int]:
        """Insert a batch of chunks and index their text in FTS5, returning SQLite rowids."""
        if not chunks:
            return []
        now = time.time()
        rowids: List[int] = []
        with self._lock:
            conn = self._get_conn()
            with conn:
                for idx, chunk in enumerate(chunks):
                    text = str(chunk.get("text", ""))
                    chunk_id = str(chunk.get("chunk_id") or f"c{idx}")
                    page = int(chunk.get("page", 1))
                    char_count = int(chunk.get("char_count", len(text)))
                    raw_embedding = chunk.get("embedding_blob")
                    if raw_embedding is None and isinstance(
                        chunk.get("embedding"), (bytes, bytearray, memoryview)
                    ):
                        raw_embedding = bytes(chunk["embedding"])

                    cursor = conn.execute(
                        """
                        INSERT INTO chunks (
                            doc_id, chunk_id, page, text, char_count,
                            embedding_blob, is_deleted, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (doc_id, chunk_id, page, text, char_count, raw_embedding, now),
                    )
                    rowid = int(cursor.lastrowid)
                    conn.execute(
                        "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                        (rowid, text),
                    )
                    rowids.append(rowid)
        return rowids

    def get_chunks_by_rowids(self, rowids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch active (is_deleted = 0) chunks keyed by SQLite rowid."""
        if not rowids:
            return {}
        unique_ids = list(dict.fromkeys(int(r) for r in rowids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                f"""
                SELECT c.id, c.doc_id, c.chunk_id, c.page, c.text, c.char_count,
                       c.is_deleted, COALESCE(d.file_name, '') AS file_name
                FROM chunks c
                LEFT JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.id IN ({placeholders}) AND c.is_deleted = 0
                """,
                unique_ids,
            ).fetchall()
            return {int(row["id"]): _row_to_chunk(row) for row in rows}

    def get_active_rowids_for_documents(self, doc_ids: List[str]) -> Set[int]:
        """Return active (is_deleted = 0) chunk rowids belonging to the given document IDs."""
        if not doc_ids:
            return set()
        unique_ids = list(dict.fromkeys(doc_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                f"SELECT id FROM chunks WHERE doc_id IN ({placeholders}) AND is_deleted = 0",
                unique_ids,
            ).fetchall()
            return {int(row["id"]) for row in rows}

    def search_bm25(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        limit: int = 24,
    ) -> List[Dict[str, Any]]:
        """Search active chunks using FTS5 BM25 with sanitized query tokens."""
        if limit <= 0:
            return []
        if document_ids is not None and len(document_ids) == 0:
            return []

        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        params: List[Any] = [fts_query]
        doc_filter = ""
        if document_ids is not None:
            placeholders = ",".join("?" for _ in document_ids)
            doc_filter = f"AND c.doc_id IN ({placeholders})"
            params.extend(document_ids)
        params.append(limit)

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                f"""
                SELECT c.id, c.doc_id, c.chunk_id, c.page, c.text, c.char_count,
                       c.is_deleted, COALESCE(d.file_name, '') AS file_name,
                       bm25(chunks_fts) AS bm25_raw
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                LEFT JOIN documents d ON d.doc_id = c.doc_id
                WHERE chunks_fts MATCH ? AND c.is_deleted = 0 {doc_filter}
                ORDER BY bm25_raw ASC
                LIMIT ?
                """,
                params,
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = _row_to_chunk(row)
            # SQLite FTS5 bm25() returns more negative values for stronger matches.
            item["score"] = round(-float(row["bm25_raw"]), 6)
            results.append(item)
        return results

    def insert_section_summaries(
        self,
        doc_id: str,
        summaries: List[Dict[str, Any]],
    ) -> None:
        """Persist section-level summaries for a document."""
        if not summaries:
            return
        now = time.time()
        with self._lock:
            conn = self._get_conn()
            with conn:
                for idx, summary in enumerate(summaries):
                    start_page = int(summary.get("start_page", 1))
                    end_page = int(summary.get("end_page", start_page))
                    conn.execute(
                        """
                        INSERT INTO section_summaries (
                            doc_id, section_index, start_page, end_page,
                            title, summary, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            int(summary.get("section_index", idx)),
                            start_page,
                            end_page,
                            str(summary.get("title", "")),
                            str(summary.get("summary", summary.get("text", ""))),
                            now,
                        ),
                    )

    def get_section_summaries(
        self,
        document_ids: Optional[List[str]] = None,
        limit: int = 12,
    ) -> List[Dict[str, Any]]:
        """Retrieve section summaries sampled across all target documents and page ranges."""
        if limit <= 0:
            return []
        if document_ids is not None and len(document_ids) == 0:
            return []

        params: List[Any] = []
        where_clause = ""
        if document_ids is not None:
            unique_doc_ids = list(dict.fromkeys(document_ids))
            placeholders = ",".join("?" for _ in unique_doc_ids)
            where_clause = f"WHERE s.doc_id IN ({placeholders})"
            params.extend(unique_doc_ids)
        else:
            unique_doc_ids = None

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                f"""
                SELECT s.id, s.doc_id, s.section_index, s.start_page, s.end_page,
                       s.title, s.summary, s.created_at,
                       COALESCE(d.file_name, '') AS file_name
                FROM section_summaries s
                LEFT JOIN documents d ON d.doc_id = s.doc_id
                {where_clause}
                ORDER BY s.doc_id ASC, s.section_index ASC, s.start_page ASC
                """,
                params,
            ).fetchall()

        if not rows:
            return []

        by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            by_doc.setdefault(row["doc_id"], []).append(_row_to_section_summary(row))

        doc_order = (
            [doc_id for doc_id in unique_doc_ids if doc_id in by_doc]
            if unique_doc_ids is not None
            else list(by_doc.keys())
        )
        if not doc_order:
            return []

        available_counts = {doc_id: len(by_doc[doc_id]) for doc_id in doc_order}
        quotas = _allocate_round_robin_quotas(doc_order, available_counts, limit)

        sampled: List[Dict[str, Any]] = []
        for doc_id in doc_order:
            sampled.extend(_sample_evenly(by_doc[doc_id], quotas[doc_id]))
        return sampled[:limit]

    def create_conversation(
        self,
        conversation_id: str,
        title: str,
        document_scope: str,
    ) -> None:
        """Create a new conversation record."""
        now = time.time()
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO conversations (
                        conversation_id, title, document_scope, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (conversation_id, title, document_scope, now, now),
                )

    def list_conversations(self) -> List[Dict[str, Any]]:
        """List all conversations ordered by most recently updated."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT c.conversation_id, c.title, c.document_scope,
                       c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC, c.created_at DESC, c.rowid DESC
                """
            ).fetchall()
            return [
                {
                    "conversation_id": row["conversation_id"],
                    "title": row["title"],
                    "document_scope": row["document_scope"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "message_count": row["message_count"],
                }
                for row in rows
            ]

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Get a conversation along with its messages."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "conversation_id": row["conversation_id"],
                "title": row["title"],
                "document_scope": row["document_scope"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "messages": self.get_messages(conversation_id, limit=100),
            }

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and its messages via cascade."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                )
                return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Append a message to a conversation and return its message ID."""
        now = time.time()
        sources_json = json.dumps(sources) if sources is not None else None
        with self._lock:
            conn = self._get_conn()
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO messages (
                        conversation_id, role, content, sources_json, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (conversation_id, role, content, sources_json, now),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                    (now, conversation_id),
                )
                return int(cur.lastrowid)

    def get_messages(
        self,
        conversation_id: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch up to `limit` most recent messages in chronological order."""
        if limit <= 0:
            return []
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, sources_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [_row_to_message(row) for row in reversed(rows)]

    def get_cache_entries(
        self,
        scope_key: str,
        min_created_at: float,
    ) -> List[Dict[str, Any]]:
        """Retrieve semantic cache entries matching scope_key within TTL."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT id, scope_key, query_text, embedding_blob,
                       answer, sources_json, created_at
                FROM semantic_cache
                WHERE scope_key = ? AND created_at >= ?
                ORDER BY created_at DESC, id DESC
                """,
                (scope_key, min_created_at),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "scope_key": row["scope_key"],
                    "query_text": row["query_text"],
                    "embedding_bytes": bytes(row["embedding_blob"]),
                    "answer": row["answer"],
                    "sources": json.loads(row["sources_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def insert_cache_entry(
        self,
        scope_key: str,
        query_text: str,
        embedding_bytes: bytes,
        answer: str,
        sources: List[Dict[str, Any]],
    ) -> None:
        """Store a semantic cache entry."""
        now = time.time()
        sources_json = json.dumps(sources)
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO semantic_cache (
                        scope_key, query_text, embedding_blob,
                        answer, sources_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (scope_key, query_text, bytes(embedding_bytes), answer, sources_json, now),
                )

    def _invalidate_cache_locked(self, conn: sqlite3.Connection, doc_id: str) -> None:
        rows = conn.execute("SELECT id, scope_key FROM semantic_cache").fetchall()
        ids_to_delete = [
            row["id"]
            for row in rows
            if _scope_matches_document(row["scope_key"], doc_id)
        ]
        if ids_to_delete:
            placeholders = ",".join("?" for _ in ids_to_delete)
            conn.execute(
                f"DELETE FROM semantic_cache WHERE id IN ({placeholders})",
                ids_to_delete,
            )

    def invalidate_cache_for_document(self, doc_id: str) -> None:
        """Invalidate semantic cache entries whose scope includes `doc_id`."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                self._invalidate_cache_locked(conn, doc_id)


db_service = DatabaseService()
