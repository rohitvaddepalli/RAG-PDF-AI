"""SQLite-backed semantic query cache service."""

import time
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import settings
from app.services.db_service import DatabaseService, db_service


def _normalize_vector(vector: np.ndarray) -> Optional[np.ndarray]:
    """Convert an array to a 1D L2-normalized float32 vector, or None if invalid."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return (arr / norm).astype(np.float32)


def _compute_cosine_similarity(
    normalized_query: np.ndarray,
    raw_embedding_bytes: Optional[bytes],
) -> Optional[float]:
    """Return cosine similarity clamped to [-1, 1], or None when bytes are invalid."""
    if not raw_embedding_bytes:
        return None
    entry_vector = np.frombuffer(raw_embedding_bytes, dtype=np.float32)
    if entry_vector.shape != normalized_query.shape:
        return None
    normalized_entry = _normalize_vector(entry_vector)
    if normalized_entry is None:
        return None
    similarity = float(np.dot(normalized_query, normalized_entry))
    return min(1.0, max(-1.0, similarity))


class SemanticCacheService:
    """Semantic similarity cache scoped by document selection and TTL."""

    def __init__(self, db: Optional[DatabaseService] = None) -> None:
        self._db = db

    @property
    def db(self) -> DatabaseService:
        """Return the configured database service or the global singleton."""
        return self._db if self._db is not None else db_service

    @staticmethod
    def make_scope_key(document_ids: Optional[List[str]]) -> str:
        """Build a deterministic comma-separated scope key (e.g. 'doc1,doc2' or '__all__')."""
        if not document_ids:
            return "__all__"
        unique_ids = sorted(
            {str(doc_id).strip() for doc_id in document_ids if str(doc_id).strip()}
        )
        return ",".join(unique_ids) if unique_ids else "__all__"

    def get_cached_answer(
        self,
        scope_key: str,
        query_vector: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Return the highest-similarity cached answer meeting threshold within TTL."""
        ttl_seconds = settings.SEMANTIC_CACHE_TTL_SECONDS
        if ttl_seconds <= 0:
            return None

        normalized_query = _normalize_vector(query_vector)
        if normalized_query is None:
            return None

        min_created_at = time.time() - ttl_seconds
        entries = self.db.get_cache_entries(scope_key, min_created_at)
        if not entries:
            return None

        threshold = settings.SEMANTIC_CACHE_THRESHOLD
        best_entry: Optional[Dict[str, Any]] = None
        best_similarity = -1.0

        for entry in entries:
            similarity = _compute_cosine_similarity(
                normalized_query, entry.get("embedding_bytes")
            )
            if similarity is None:
                continue
            if similarity >= threshold and similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        if best_entry is None:
            return None

        return {
            "answer": best_entry["answer"],
            "sources": best_entry["sources"],
            "similarity": best_similarity,
        }

    def set_cached_answer(
        self,
        scope_key: str,
        query_text: str,
        query_vector: np.ndarray,
        answer: str,
        sources: List[Dict[str, Any]],
    ) -> None:
        """Normalize and persist a semantic cache entry for the given scope."""
        normalized_query = _normalize_vector(query_vector)
        if normalized_query is None:
            return

        self.db.insert_cache_entry(
            scope_key=scope_key,
            query_text=query_text,
            embedding_bytes=normalized_query.astype(np.float32).tobytes(),
            answer=answer,
            sources=sources,
        )


semantic_cache = SemanticCacheService()
