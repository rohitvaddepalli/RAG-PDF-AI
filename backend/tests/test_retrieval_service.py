"""Unit tests for persistent DocumentStore, hybrid RRF search, and reranking."""

from unittest.mock import MagicMock
import numpy as np
import pytest

from app.config import settings
from app.services.db_service import DatabaseService
from app.services.retrieval_service import DocumentStore


def _make_store(tmp_path, name: str = "store") -> DocumentStore:
    db = DatabaseService(db_path=tmp_path / f"{name}.db")
    store = DocumentStore(db=db, index_dir=tmp_path / f"{name}_hnsw")
    store.init_index()
    return store


def test_document_store_add_and_search(tmp_path):
    store = _make_store(tmp_path)
    doc_id = "test_doc_1"
    chunks = [
        {"page": 1, "text": "Python is a popular programming language.", "chunk_id": "c1"},
        {"page": 2, "text": "Photosynthesis is the process by which plants make food.", "chunk_id": "c2"},
    ]
    emb1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    matrix = np.vstack([emb1, emb2])

    store.add_document(doc_id, chunks, matrix, page_count=2, file_name="intro.pdf")
    assert store.document_count() == 1

    doc = store.get_document(doc_id)
    assert doc is not None
    assert doc["file_name"] == "intro.pdf"
    assert doc["page_count"] == 2

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results = store.search(doc_id, query_vec, top_k=2, threshold=0.3, use_reranker=False)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["page"] == 1
    assert results[0]["score"] == 1.0
    assert results[0]["document_id"] == doc_id
    assert results[0]["file_name"] == "intro.pdf"


def test_document_store_threshold_filtering(tmp_path):
    store = _make_store(tmp_path)
    doc_id = "test_doc_threshold"
    chunks = [{"page": 1, "text": "Topic A", "chunk_id": "c1"}]
    emb = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    matrix = np.vstack([emb])
    store.add_document(doc_id, chunks, matrix, page_count=1)

    query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    results = store.search(doc_id, query, top_k=4, threshold=0.3, use_reranker=False)
    assert len(results) == 0


def test_vector_persistence_across_reload(tmp_path):
    db_path = tmp_path / "persist.db"
    idx_dir = tmp_path / "persist_hnsw"

    db1 = DatabaseService(db_path=db_path)
    store1 = DocumentStore(db=db1, index_dir=idx_dir)
    store1.init_index()
    chunks = [
        {"page": 1, "text": "Persistent vector storage using NumPy and SQLite.", "chunk_id": "c1"},
    ]
    matrix = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    store1.add_document("doc_persist", chunks, matrix, page_count=1, file_name="persist.pdf")
    store1.add_chunks_batch(
        "doc_persist",
        [{"page": 2, "text": "Incremental batch persistence.", "chunk_id": "c2"}],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    )
    db1.close()

    # Reload from disk into a fresh DocumentStore instance
    db2 = DatabaseService(db_path=db_path)
    store2 = DocumentStore(db=db2, index_dir=idx_dir)
    store2.init_index()

    assert store2.document_count() == 1
    results = store2.search(
        "doc_persist",
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        query_text="NumPy SQLite",
        top_k=2,
        threshold=0.2,
        use_reranker=False,
    )
    assert len(results) >= 1
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["file_name"] == "persist.pdf"
    db2.close()


def test_empty_index_returns_empty(tmp_path):
    store = _make_store(tmp_path)
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    assert store.search(None, query_vec, query_text="anything", use_reranker=False) == []
    assert store.search("missing_doc", query_vec, query_text="anything", use_reranker=False) == []


def test_hybrid_search_and_multi_doc_scope(tmp_path):
    store = _make_store(tmp_path)

    doc1_chunks = [
        {"page": 1, "text": "General architecture overview of distributed systems.", "chunk_id": "c1"},
        {"page": 2, "text": "Exact token XYZZY_42 configures the retry backoff.", "chunk_id": "c2"},
    ]
    doc1_embs = np.array(
        [
            [0.9, 0.4358899, 0.0],
            [0.6, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    store.add_document("doc1", doc1_chunks, doc1_embs, page_count=2, file_name="doc1.pdf")

    doc2_chunks = [
        {"page": 1, "text": "XYZZY_42 is also mentioned in the second PDF.", "chunk_id": "c3"},
    ]
    doc2_embs = np.array([[0.95, 0.31225, 0.0]], dtype=np.float32)
    store.add_document("doc2", doc2_chunks, doc2_embs, page_count=1, file_name="doc2.pdf")

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Scoped to doc1: excludes doc2 and BM25 boosts c2 (which matches XYZZY_42) over c1 via RRF
    doc1_results = store.search(
        None,
        query_vec,
        query_text="XYZZY_42",
        top_k=4,
        threshold=0.2,
        document_ids=["doc1"],
        use_reranker=False,
    )
    assert len(doc1_results) == 2
    assert all(r["document_id"] == "doc1" for r in doc1_results)
    assert doc1_results[0]["chunk_id"] == "c2"

    # Unscoped (document_ids=None, document_id=None): searches across both documents
    all_results = store.search(
        None,
        query_vec,
        query_text="XYZZY_42",
        top_k=5,
        threshold=0.2,
        document_ids=None,
        use_reranker=False,
    )
    doc_ids_returned = {r["document_id"] for r in all_results}
    assert doc_ids_returned == {"doc1", "doc2"}

    # Explicit empty scope returns []
    assert store.search(None, query_vec, query_text="XYZZY_42", document_ids=[], use_reranker=False) == []


def test_reranker_called_and_fallback(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    chunks = [
        {"page": 1, "text": "First candidate with high dense score.", "chunk_id": "c1"},
        {"page": 2, "text": "Second candidate that cross-encoder prefers.", "chunk_id": "c2"},
    ]
    embs = np.array([[0.95, 0.31225, 0.0], [0.7, 0.71414, 0.0]], dtype=np.float32)
    store.add_document("doc_rr", chunks, embs, page_count=2, file_name="rr.pdf")

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([0.1, 0.95], dtype=np.float32)
    mock_ce_cls = MagicMock(return_value=fake_model)
    monkeypatch.setattr("app.services.retrieval_service.CrossEncoder", mock_ce_cls)
    monkeypatch.setattr(settings, "ENABLE_RERANKER", True)

    reranked = store.search(
        "doc_rr",
        query_vec,
        query_text="which candidate",
        top_k=2,
        threshold=0.2,
        use_reranker=True,
    )
    assert len(reranked) == 2
    assert reranked[0]["chunk_id"] == "c2"
    assert reranked[0]["score"] == pytest.approx(0.95, abs=1e-4)
    fake_model.predict.assert_called_once()

    # use_reranker=False must bypass CrossEncoder and keep RRF order (c1 first)
    fake_model.predict.reset_mock()
    no_rr = store.search(
        "doc_rr",
        query_vec,
        query_text="which candidate",
        top_k=2,
        threshold=0.2,
        use_reranker=False,
    )
    fake_model.predict.assert_not_called()
    assert no_rr[0]["chunk_id"] == "c1"

    # Fallback when CrossEncoder loader raises an exception
    failing_store = _make_store(tmp_path, name="failing")
    failing_store.add_document("doc_fail", chunks, embs, page_count=2, file_name="fail.pdf")
    monkeypatch.setattr(
        "app.services.retrieval_service.CrossEncoder",
        MagicMock(side_effect=RuntimeError("Model download blocked")),
    )
    fallback_results = failing_store.search(
        "doc_fail",
        query_vec,
        query_text="which candidate",
        top_k=2,
        threshold=0.2,
        use_reranker=True,
    )
    assert len(fallback_results) == 2
    assert fallback_results[0]["chunk_id"] == "c1"


def test_deleted_document_excluded_from_search(tmp_path):
    db_path = tmp_path / "delete.db"
    idx_dir = tmp_path / "delete_hnsw"
    db = DatabaseService(db_path=db_path)
    store = DocumentStore(db=db, index_dir=idx_dir)
    store.init_index()

    store.add_document(
        "doc1",
        [{"page": 1, "text": "Quantum entanglement secrets in doc1.", "chunk_id": "c1"}],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        page_count=1,
        file_name="doc1.pdf",
    )
    store.add_document(
        "doc2",
        [{"page": 1, "text": "Quantum entanglement summary in doc2.", "chunk_id": "c2"}],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        page_count=1,
        file_name="doc2.pdf",
    )

    assert store.delete_document("doc1") is True
    assert store.delete_document("doc1") is False
    assert store.document_count() == 1

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert store.search("doc1", query_vec, query_text="Quantum", use_reranker=False) == []

    remaining = store.search(None, query_vec, query_text="Quantum", use_reranker=False)
    assert len(remaining) == 1
    assert remaining[0]["document_id"] == "doc2"
    db.close()

    # Verify deletion persists across reload
    db_reloaded = DatabaseService(db_path=db_path)
    store_reloaded = DocumentStore(db=db_reloaded, index_dir=idx_dir)
    store_reloaded.init_index()
    assert store_reloaded.document_count() == 1
    assert store_reloaded.search("doc1", query_vec, query_text="Quantum", use_reranker=False) == []
    reloaded_remaining = store_reloaded.search(None, query_vec, query_text="Quantum", use_reranker=False)
    assert len(reloaded_remaining) == 1
    assert reloaded_remaining[0]["document_id"] == "doc2"
    db_reloaded.close()


def test_calibrated_scores_for_rrf_and_raw_reranker_logits(tmp_path, monkeypatch):
    store = _make_store(tmp_path, name="calibrated")
    chunks = [
        {"page": 1, "text": "Calibrated XYZZY_CAL score test one.", "chunk_id": "c1"},
        {"page": 2, "text": "Calibrated XYZZY_CAL score test two.", "chunk_id": "c2"},
    ]
    embs = np.array([[0.9, 0.4358899, 0.0], [0.7, 0.71414, 0.0]], dtype=np.float32)
    store.add_document("doc_cal", chunks, embs, page_count=2, file_name="cal.pdf")

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Hybrid RRF without reranker should still return calibrated [0, 1] scores, not ~0.032
    rrf_results = store.search(
        "doc_cal",
        query_vec,
        query_text="XYZZY_CAL",
        top_k=2,
        threshold=0.2,
        use_reranker=False,
    )
    assert len(rrf_results) == 2
    assert all(0.5 <= r["score"] <= 1.0 for r in rrf_results)

    # Raw unbounded CrossEncoder logits (outside [0, 1]) should be sigmoid-calibrated into (0, 1)
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([-4.0, 4.0], dtype=np.float32)
    monkeypatch.setattr("app.services.retrieval_service.CrossEncoder", MagicMock(return_value=fake_model))
    monkeypatch.setattr(settings, "ENABLE_RERANKER", True)

    reranked = store.search(
        "doc_cal",
        query_vec,
        query_text="XYZZY_CAL",
        top_k=2,
        threshold=0.2,
        use_reranker=True,
    )
    assert len(reranked) == 2
    assert reranked[0]["chunk_id"] == "c2"
    assert 0.9 < reranked[0]["score"] < 1.0
    assert 0.0 < reranked[1]["score"] < 0.1


def test_scoped_dense_search_prefilters_and_deferred_save_index(tmp_path):
    db_path = tmp_path / "scoped.db"
    idx_dir = tmp_path / "scoped_hnsw"
    db = DatabaseService(db_path=db_path)
    store = DocumentStore(db=db, index_dir=idx_dir)
    store.init_index()

    db.create_document("doc_s1", "s1.pdf", page_count=1, status="processing")
    db.create_document("doc_s2", "s2.pdf", page_count=1, status="processing")

    store.add_chunks_batch(
        "doc_s1",
        [{"page": 1, "text": "Scoped alpha vector", "chunk_id": "s1_c1"}],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        persist=False,
    )
    assert not (idx_dir / "vectors.npy").exists()

    store.add_chunks_batch(
        "doc_s2",
        [{"page": 1, "text": "Scoped beta vector", "chunk_id": "s2_c1"}],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        persist=False,
    )
    store.save_index()
    assert (idx_dir / "vectors.npy").exists()

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results = store.search(
        None,
        query_vec,
        query_text="",
        top_k=5,
        threshold=0.2,
        document_ids=["doc_s2"],
        use_reranker=False,
    )
    assert len(results) == 1
    assert results[0]["document_id"] == "doc_s2"
    assert results[0]["chunk_id"] == "s2_c1"
    db.close()
