"""Persistent NumPy + SQLite vector store, hybrid RRF search, and cross-encoder reranking."""

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from app.config import settings
from app.services.db_service import DatabaseService, db_service

try:
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover - optional runtime fallback
    CrossEncoder = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_RRF_K = 60
_SQLITE_BATCH_SIZE = 500


def _normalize_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 2D array."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, arr / safe_norms, 0.0).astype(np.float32)


def _format_result(chunk: Dict[str, Any], score: float) -> Dict[str, Any]:
    """Build the standardized retrieval result dictionary."""
    return {
        "page": int(chunk["page"]),
        "snippet": chunk["text"],
        "score": score,
        "chunk_id": chunk.get("chunk_id", ""),
        "document_id": chunk.get("document_id", chunk.get("doc_id", "")),
        "file_name": chunk.get("file_name", ""),
    }


class DocumentStore:
    """Thread-safe disk-persisted vector index paired with SQLite FTS5 hybrid search."""

    def __init__(
        self,
        db: Optional[DatabaseService] = None,
        index_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self._db: DatabaseService = db if db is not None else db_service
        self._explicit_index_dir: Optional[Path] = (
            Path(index_dir) if index_dir is not None else None
        )
        self._lock = threading.RLock()
        self._vectors: Optional[np.ndarray] = None
        self._rowids: np.ndarray = np.empty((0,), dtype=np.int64)
        self._initialized: bool = False
        self._reranker: Optional[Any] = None

    @property
    def index_dir(self) -> Path:
        """Resolve the directory storing persisted NumPy vector index files."""
        return (
            self._explicit_index_dir
            if self._explicit_index_dir is not None
            else Path(settings.HNSW_DIR)
        )

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.init_index()

    def _get_chunks_batched(self, rowids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch active chunks from SQLite without exceeding parameter limits."""
        if not rowids:
            return {}
        merged: Dict[int, Dict[str, Any]] = {}
        for start in range(0, len(rowids), _SQLITE_BATCH_SIZE):
            batch = rowids[start : start + _SQLITE_BATCH_SIZE]
            merged.update(self._db.get_chunks_by_rowids(batch))
        return merged

    def _save_index_locked(self) -> None:
        """Atomically persist vectors and rowids to disk (caller holds self._lock)."""
        target_dir = self.index_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        vectors_to_save = (
            self._vectors
            if self._vectors is not None
            else np.empty((0, 0), dtype=np.float32)
        )
        rowids_to_save = self._rowids

        vec_tmp = target_dir / "vectors.tmp.npy"
        rid_tmp = target_dir / "rowids.tmp.npy"
        with open(vec_tmp, "wb") as f:
            np.save(f, vectors_to_save)
        with open(rid_tmp, "wb") as f:
            np.save(f, rowids_to_save)

        os.replace(vec_tmp, target_dir / "vectors.npy")
        os.replace(rid_tmp, target_dir / "rowids.npy")

    def _compact_locked(self) -> bool:
        """Remove vectors whose SQLite rowids are deleted or missing; return True if modified."""
        if self._vectors is None or self._rowids.size == 0:
            return False

        active_chunks = self._get_chunks_batched(self._rowids.tolist())
        mask = np.array(
            [int(rid) in active_chunks for rid in self._rowids],
            dtype=bool,
        )
        if bool(np.all(mask)):
            return False

        if not bool(np.any(mask)):
            self._vectors = None
            self._rowids = np.empty((0,), dtype=np.int64)
        else:
            self._vectors = np.ascontiguousarray(self._vectors[mask], dtype=np.float32)
            self._rowids = np.ascontiguousarray(self._rowids[mask], dtype=np.int64)
        return True

    def init_index(self) -> None:
        """Initialize SQLite schema and load persisted NumPy vector index from disk."""
        with self._lock:
            self._db.init_db()
            target_dir = self.index_dir
            target_dir.mkdir(parents=True, exist_ok=True)

            vectors_path = target_dir / "vectors.npy"
            rowids_path = target_dir / "rowids.npy"

            if vectors_path.exists() and rowids_path.exists():
                vectors = np.load(vectors_path, allow_pickle=False)
                rowids = np.asarray(
                    np.load(rowids_path, allow_pickle=False),
                    dtype=np.int64,
                ).reshape(-1)

                if rowids.size == 0 or vectors.size == 0:
                    self._vectors = None
                    self._rowids = np.empty((0,), dtype=np.int64)
                else:
                    vectors = np.asarray(vectors, dtype=np.float32)
                    if vectors.ndim == 1:
                        vectors = vectors.reshape(1, -1)
                    if vectors.shape[0] != rowids.shape[0]:
                        min_len = min(vectors.shape[0], rowids.shape[0])
                        vectors = vectors[:min_len]
                        rowids = rowids[:min_len]
                    self._vectors = _normalize_matrix(vectors)
                    self._rowids = rowids
                    if self._compact_locked():
                        self._save_index_locked()
            else:
                self._vectors = None
                self._rowids = np.empty((0,), dtype=np.int64)

            self._initialized = True

    def add_document(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        page_count: int,
        file_name: Optional[str] = None,
    ) -> None:
        """Persist a document, its chunks, and normalized embeddings."""
        self._ensure_initialized()
        with self._lock:
            if self._db.get_document(document_id) is None:
                self._db.create_document(
                    doc_id=document_id,
                    file_name=file_name or "document.pdf",
                    page_count=page_count,
                    status="ready",
                )
            self.add_chunks_batch(document_id, chunks, embeddings)
            self._db.update_document_status(
                doc_id=document_id,
                status="ready",
                processed_pages=page_count,
                page_count=page_count,
                chunk_count=len(chunks),
            )

    def save_index(self) -> None:
        """Persist the current in-memory vector index to disk."""
        self._ensure_initialized()
        with self._lock:
            self._save_index_locked()

    def add_chunks_batch(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        persist: bool = True,
    ) -> None:
        """Append a batch of chunks and embeddings to SQLite and the vector index."""
        self._ensure_initialized()
        if not chunks:
            return

        norm_embs = _normalize_matrix(embeddings)
        if norm_embs.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding rows ({norm_embs.shape[0]})."
            )

        with self._lock:
            if self._vectors is not None and self._vectors.shape[1] != norm_embs.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._vectors.shape[1]}, "
                    f"got {norm_embs.shape[1]}."
                )

            rowids = self._db.insert_chunks_batch(document_id, chunks)
            new_rowids = np.asarray(rowids, dtype=np.int64)

            if self._vectors is None or self._vectors.size == 0:
                self._vectors = norm_embs
                self._rowids = new_rowids
            else:
                self._vectors = np.vstack([self._vectors, norm_embs])
                self._rowids = np.concatenate([self._rowids, new_rowids])

            if persist:
                self._save_index_locked()

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve document metadata from SQLite."""
        self._ensure_initialized()
        return self._db.get_document(document_id)

    def delete_document(self, document_id: str) -> bool:
        """Delete a document from SQLite and compact its vectors out of the persisted index."""
        self._ensure_initialized()
        with self._lock:
            deleted = self._db.delete_document(document_id)
            if not deleted:
                return False
            if self._compact_locked():
                self._save_index_locked()
            return True

    def document_count(self) -> int:
        """Return total number of persisted documents."""
        self._ensure_initialized()
        return len(self._db.list_documents())

    def _get_reranker(self) -> Optional[Any]:
        """Lazy-load CrossEncoder model; return None on failure or when disabled."""
        if not settings.ENABLE_RERANKER or CrossEncoder is None:
            return None
        if self._reranker is not None:
            return self._reranker
        try:
            self._reranker = CrossEncoder(settings.RERANKER_MODEL_NAME)
            return self._reranker
        except Exception as exc:
            logger.warning(
                "CrossEncoder load failed (%s); falling back to RRF ordering.", exc
            )
            return None

    def rerank_chunks(
        self,
        query_text: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Rerank candidates using CrossEncoder, falling back cleanly to input order."""
        if not candidates or top_k <= 0:
            return []
        if not query_text.strip() or not settings.ENABLE_RERANKER:
            return candidates[:top_k]

        reranker = self._get_reranker()
        if reranker is None:
            return candidates[:top_k]

        try:
            pairs = [(query_text, c["snippet"]) for c in candidates]
            scores = reranker.predict(pairs)
            rescored = []
            for cand, raw_score in zip(candidates, scores):
                s = float(raw_score)
                if 0.0 <= s <= 1.0:
                    calibrated = round(s, 4)
                else:
                    clamped = max(-20.0, min(20.0, s))
                    calibrated = round(1.0 / (1.0 + math.exp(-clamped)), 4)
                rescored.append({**cand, "score": calibrated})
            rescored.sort(key=lambda item: item["score"], reverse=True)
            return rescored[:top_k]
        except Exception as exc:
            logger.warning(
                "CrossEncoder predict failed (%s); falling back to RRF ordering.", exc
            )
            return candidates[:top_k]

    def _dense_search(
        self,
        vectors: np.ndarray,
        rowids: np.ndarray,
        query_unit: np.ndarray,
        target_doc_ids: Optional[List[str]],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Run cosine similarity scan and filter against active SQLite chunks."""
        target_set = set(target_doc_ids) if target_doc_ids is not None else None
        if target_doc_ids is not None:
            active_rids = self._db.get_active_rowids_for_documents(target_doc_ids)
            if not active_rids:
                return []
            mask = np.array([int(rid) in active_rids for rid in rowids], dtype=bool)
            if not bool(np.any(mask)):
                return []
            vectors = vectors[mask]
            rowids = rowids[mask]

        similarities = np.clip(vectors @ query_unit, -1.0, 1.0)
        sorted_indices = np.argsort(-similarities)

        dense_candidates: List[Dict[str, Any]] = []
        batch_size = min(_SQLITE_BATCH_SIZE, max(limit * 2, 128))
        total = int(sorted_indices.shape[0])

        for start in range(0, total, batch_size):
            idx_slice = sorted_indices[start : start + batch_size]
            batch_rids = [int(rowids[i]) for i in idx_slice]
            chunk_map = self._get_chunks_batched(batch_rids)

            for i in idx_slice:
                rid = int(rowids[i])
                chunk = chunk_map.get(rid)
                if chunk is None:
                    continue
                if target_set is not None and chunk["document_id"] not in target_set:
                    continue
                dense_candidates.append(
                    {
                        "rowid": rid,
                        "chunk": chunk,
                        "dense_score": float(similarities[i]),
                    }
                )
                if len(dense_candidates) >= limit:
                    return dense_candidates

        return dense_candidates

    def search(
        self,
        document_id: Optional[str],
        query_vector: np.ndarray,
        query_text: str = "",
        top_k: int = settings.DEFAULT_TOP_K,
        threshold: float = settings.RELEVANCE_THRESHOLD,
        document_ids: Optional[List[str]] = None,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid dense + FTS5 BM25 search with Reciprocal Rank Fusion and optional reranking.
        """
        if document_ids is not None:
            if len(document_ids) == 0:
                return []
            target_doc_ids: Optional[List[str]] = list(dict.fromkeys(document_ids))
        elif document_id is not None:
            target_doc_ids = [document_id]
        else:
            target_doc_ids = None

        if top_k <= 0:
            return []

        self._ensure_initialized()
        with self._lock:
            vectors = self._vectors
            rowids = self._rowids

        if vectors is None or vectors.shape[0] == 0 or rowids.size == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q.size == 0 or q_norm <= 1e-12 or q.shape[0] != vectors.shape[1]:
            return []
        query_unit = q / q_norm

        candidate_k = max(int(settings.CANDIDATE_TOP_K), int(top_k))
        dense_candidates = self._dense_search(
            vectors=vectors,
            rowids=rowids,
            query_unit=query_unit,
            target_doc_ids=target_doc_ids,
            limit=candidate_k,
        )
        if not dense_candidates:
            return []

        max_dense_score = dense_candidates[0]["dense_score"]
        if threshold > 0 and max_dense_score < threshold:
            return []

        dense_filtered = [
            cand for cand in dense_candidates if cand["dense_score"] >= threshold
        ]
        if not dense_filtered:
            return []

        cleaned_query = query_text.strip()
        bm25_results = (
            self._db.search_bm25(
                cleaned_query, document_ids=target_doc_ids, limit=candidate_k
            )
            if cleaned_query
            else []
        )

        if not bm25_results:
            fused_candidates = [
                _format_result(cand["chunk"], round(cand["dense_score"], 4))
                for cand in dense_filtered
            ]
        else:
            rrf_scores: Dict[int, float] = {}
            chunk_by_rid: Dict[int, Dict[str, Any]] = {}
            dense_score_by_rid: Dict[int, float] = {}

            for rank, cand in enumerate(dense_filtered, start=1):
                rid = cand["rowid"]
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (_RRF_K + rank)
                chunk_by_rid[rid] = cand["chunk"]
                dense_score_by_rid[rid] = cand["dense_score"]

            for rank, bm_item in enumerate(bm25_results, start=1):
                rid = int(bm_item["rowid"])
                rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (_RRF_K + rank)
                chunk_by_rid.setdefault(rid, bm_item)

            ranked_rids = sorted(
                rrf_scores.keys(),
                key=lambda rid: (rrf_scores[rid], dense_score_by_rid.get(rid, -1.0)),
                reverse=True,
            )
            fused_candidates = [
                _format_result(
                    chunk_by_rid[rid],
                    round(
                        max(0.0, min(1.0, dense_score_by_rid[rid]))
                        if rid in dense_score_by_rid
                        else min(1.0, rrf_scores[rid] * (_RRF_K + 1) / 2.0),
                        4,
                    ),
                )
                for rid in ranked_rids
            ]

        if use_reranker and settings.ENABLE_RERANKER and cleaned_query:
            rerank_k = min(int(top_k), int(settings.RERANK_TOP_K))
            return self.rerank_chunks(cleaned_query, fused_candidates, top_k=rerank_k)

        return fused_candidates[:top_k]


document_store = DocumentStore()
