"""Unit tests for extractive section summaries and batched async ingestion."""

import time
import fitz
import numpy as np

from app.services.db_service import DatabaseService
from app.services.ingestion_service import IngestionService, build_section_summary
from app.services.pdf_service import PDFExtractionError
from app.services.retrieval_service import DocumentStore


class _FakeEmbedder:
    """Deterministic lightweight embedder for unit tests."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[int] = []

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.calls.append(len(texts))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            seed = sum(ord(ch) for ch in text) % self.dim
            vectors[idx, seed] = 1.0
            vectors[idx, (seed + 1) % self.dim] = 0.5
        return vectors


def _create_pdf_file(path, pages_text: list[str]) -> None:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(40, 40, 555, 800), text, fontsize=10)
    doc.save(str(path))
    doc.close()


def _make_isolated_service(tmp_path, name: str = "ingest"):
    db = DatabaseService(db_path=tmp_path / f"{name}.db")
    store = DocumentStore(db=db, index_dir=tmp_path / f"{name}_hnsw")
    store.init_index()
    embedder = _FakeEmbedder()
    service = IngestionService(db=db, store=store, embedder=embedder, max_workers=2)
    return service, db, store, embedder


def test_build_section_summary_extractive():
    pages = [
        {
            "page_number": 1,
            "text": (
                "Retrieval-Augmented Generation combines dense vector search with lexical BM25. "
                "This architecture reduces hallucination by grounding answers in source documents."
            ),
        },
        {
            "page_number": 2,
            "text": (
                "Chunking splits long pages into overlapping windows of around 650 characters. "
                "Each chunk preserves its exact one-indexed page number for citation tracking."
            ),
        },
        {
            "page_number": 3,
            "text": (
                "SQLite with WAL mode stores chunk text, FTS5 full-text indexes, and metadata. "
                "Persisted NumPy arrays allow fast cosine similarity search across thousands of chunks."
            ),
        },
        {
            "page_number": 4,
            "text": (
                "Reciprocal Rank Fusion merges dense cosine rankings with BM25 lexical rankings. "
                "Optional cross-encoder reranking refines the top candidates before prompting."
            ),
        },
        {
            "page_number": 5,
            "text": (
                "Extractive section summaries capture key topics per twenty-page window without LLM calls. "
                "This enables rapid global document overviews at zero API token cost."
            ),
        },
    ]

    summary = build_section_summary(pages)
    assert summary["start_page"] == 1
    assert summary["end_page"] == 5
    assert isinstance(summary["summary_text"], str)
    assert len(summary["summary_text"]) > 0
    assert len(summary["summary_text"]) <= 1200


def test_ingest_document_updates_progress_and_summaries(tmp_path):
    service, db, store, embedder = _make_isolated_service(tmp_path, "success")
    try:
        pdf_path = tmp_path / "manual_28p.pdf"
        pages_text = [
            f"Page {idx} discusses distributed indexing, SQLite persistence, and hybrid retrieval batch {idx}."
            for idx in range(1, 29)
        ]
        _create_pdf_file(pdf_path, pages_text)

        doc_id = "doc_28p"
        db.create_document(doc_id=doc_id, file_name="manual_28p.pdf", page_count=0, status="queued")

        result = service.ingest_document_sync(doc_id, str(pdf_path))
        assert result["document_id"] == doc_id
        assert result["status"] == "completed"
        assert result["page_count"] == 28
        assert result["chunk_count"] > 0

        doc = db.get_document(doc_id)
        assert doc is not None
        assert doc["status"] == "completed"
        assert doc["page_count"] == 28
        assert doc["processed_pages"] == 28
        assert doc["chunk_count"] == result["chunk_count"]
        assert doc["error_message"] is None

        summaries = db.get_section_summaries(document_ids=[doc_id], limit=20)
        assert len(summaries) == 2
        assert summaries[0]["start_page"] == 1
        assert summaries[0]["end_page"] == 20
        assert len(summaries[0]["summary"]) > 0
        assert summaries[1]["start_page"] == 21
        assert summaries[1]["end_page"] == 28
        assert len(summaries[1]["summary"]) > 0

        # Batched ingestion: 28 pages with batch_size=25 => 2 embedder calls (25 + 3)
        assert len(embedder.calls) == 2

        query_vec = embedder.encode_texts(["SQLite persistence hybrid retrieval"])[0]
        hits = store.search(
            document_id=doc_id,
            query_vector=query_vec,
            query_text="SQLite persistence",
            top_k=3,
            threshold=0.0,
            use_reranker=False,
        )
        assert len(hits) > 0
        assert hits[0]["document_id"] == doc_id
    finally:
        service.shutdown()
        db.close()


def test_ingest_corrupted_pdf_marks_failed(tmp_path):
    service, db, _store, _embedder = _make_isolated_service(tmp_path, "corrupt")
    try:
        bad_pdf = tmp_path / "corrupted.pdf"
        bad_pdf.write_bytes(b"not a valid pdf file at all")

        doc_id = "doc_corrupt"
        db.create_document(doc_id=doc_id, file_name="corrupted.pdf", page_count=0, status="queued")

        result = service.ingest_document_sync(doc_id, str(bad_pdf))
        assert result["status"] == "failed"

        doc = db.get_document(doc_id)
        assert doc is not None
        assert doc["status"] == "failed"
        assert doc["error_message"]
        assert "Corrupted" in doc["error_message"] or "invalid" in doc["error_message"].lower()
    finally:
        service.shutdown()
        db.close()


def test_ingest_midstream_zero_word_pdf_marks_failed(tmp_path, monkeypatch):
    service, db, _store, _embedder = _make_isolated_service(tmp_path, "zero_words")
    try:
        pdf_path = tmp_path / "blank_30p.pdf"
        _create_pdf_file(pdf_path, ["" for _ in range(30)])
        monkeypatch.setattr("app.services.pdf_service._run_ocr_on_page", lambda page: "")

        doc_id = "doc_zero_words"
        db.create_document(doc_id=doc_id, file_name="blank_30p.pdf", page_count=0, status="queued")

        result = service.ingest_document_sync(doc_id, str(pdf_path))
        assert result["status"] == "failed"

        doc = db.get_document(doc_id)
        assert doc is not None
        assert doc["status"] == "failed"
        assert doc["chunk_count"] == 0
        assert doc["error_message"]
        assert "no extractable text" in doc["error_message"].lower()
    finally:
        service.shutdown()
        db.close()


def test_ingest_midstream_failure_cleans_up_partial_chunks(tmp_path, monkeypatch):
    service, db, store, embedder = _make_isolated_service(tmp_path, "partial_cleanup")
    try:
        pdf_path = tmp_path / "midstream_fail.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 placeholder")

        def _failing_iter(path, batch_size=25):
            yield 30, [
                {"page_number": i, "text": f"Valid page {i} content about vector retrieval."}
                for i in range(1, 26)
            ]
            raise PDFExtractionError("Simulated mid-stream PDF extraction failure")

        monkeypatch.setattr("app.services.ingestion_service.iter_pdf_page_batches", _failing_iter)

        doc_id = "doc_partial"
        db.create_document(doc_id=doc_id, file_name="midstream_fail.pdf", page_count=0, status="queued")

        result = service.ingest_document_sync(doc_id, str(pdf_path))
        assert result["status"] == "failed"

        doc = db.get_document(doc_id)
        assert doc is not None
        assert doc["status"] == "failed"
        assert doc["chunk_count"] == 0
        assert "mid-stream" in (doc["error_message"] or "").lower()

        # Partial chunks, FTS entries, vectors, and section summaries must be removed
        assert db.search_bm25("vector retrieval", document_ids=[doc_id]) == []
        assert db.get_section_summaries(document_ids=[doc_id]) == []
        q_vec = embedder.encode_texts(["vector retrieval"])[0]
        assert store.search(doc_id, q_vec, query_text="vector", threshold=0.0, use_reranker=False) == []
    finally:
        service.shutdown()
        db.close()


def test_enqueue_document_processes_asynchronously(tmp_path):
    service, db, _store, _embedder = _make_isolated_service(tmp_path, "async_worker")
    try:
        pdf_path = tmp_path / "async_doc.pdf"
        _create_pdf_file(pdf_path, ["Async ingestion worker processes PDFs in background threads."])

        doc_id = "doc_async"
        db.create_document(doc_id=doc_id, file_name="async_doc.pdf", page_count=0, status="queued")
        service.enqueue_document(doc_id, str(pdf_path))

        deadline = time.time() + 10.0
        doc = None
        while time.time() < deadline:
            doc = db.get_document(doc_id)
            if doc and doc["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert doc is not None
        assert doc["status"] == "completed"
        assert doc["chunk_count"] > 0
    finally:
        service.shutdown()
        db.close()


def test_ingest_subbatches_embeddings_by_64(tmp_path):
    service, db, _store, embedder = _make_isolated_service(tmp_path, "subbatch")
    try:
        pdf_path = tmp_path / "dense_10p.pdf"
        long_para = (
            "Hybrid retrieval fuses dense cosine vectors with SQLite FTS5 BM25 lexical scores. " * 40
        )
        _create_pdf_file(pdf_path, [long_para for _ in range(10)])

        doc_id = "doc_subbatch"
        db.create_document(doc_id=doc_id, file_name="dense_10p.pdf", page_count=0, status="queued")

        result = service.ingest_document_sync(doc_id, str(pdf_path))
        assert result["status"] == "completed"
        assert result["chunk_count"] > 64
        assert embedder.calls[0] == 64
        assert sum(embedder.calls) == result["chunk_count"]
    finally:
        service.shutdown()
        db.close()


def test_cancel_document_during_ingestion_cleans_up_without_recreating(tmp_path, monkeypatch):
    import threading

    service, db, store, embedder = _make_isolated_service(tmp_path, "cancel_midstream")
    try:
        pdf_path = tmp_path / "cancel_doc.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 placeholder")

        batch1_done = threading.Event()
        proceed_batch2 = threading.Event()

        def _slow_iter(path, batch_size=25):
            yield 10, [
                {"page_number": i, "text": f"Batch 1 page {i} content about cancellation."}
                for i in range(1, 6)
            ]
            batch1_done.set()
            proceed_batch2.wait(timeout=5.0)
            yield 10, [
                {"page_number": i, "text": f"Batch 2 page {i} should never be indexed."}
                for i in range(6, 11)
            ]

        monkeypatch.setattr("app.services.ingestion_service.iter_pdf_page_batches", _slow_iter)

        doc_id = "doc_cancel_active"
        db.create_document(doc_id=doc_id, file_name="cancel_doc.pdf", page_count=0, status="processing")

        worker_result = {}

        def _run():
            worker_result["res"] = service.ingest_document_sync(doc_id, str(pdf_path))

        t = threading.Thread(target=_run)
        t.start()

        assert batch1_done.wait(timeout=5.0)
        proceed_batch2.set()
        assert service.cancel_document(doc_id, timeout=5.0) is True
        t.join(timeout=5.0)

        assert worker_result["res"]["status"] == "cancelled"
        assert db.get_document(doc_id) is None
        assert db.search_bm25("cancellation", document_ids=[doc_id]) == []
        assert db.get_section_summaries(document_ids=[doc_id]) == []
        q_vec = embedder.encode_texts(["cancellation"])[0]
        assert store.search(doc_id, q_vec, query_text="cancellation", threshold=0.0, use_reranker=False) == []
    finally:
        service.shutdown()
        db.close()
