"""Unit tests for SQLite persistence and FTS5 BM25 DatabaseService."""

import sqlite3
import time

import pytest

from app.services.db_service import DatabaseService


def _make_db(tmp_path) -> DatabaseService:
    db = DatabaseService(db_path=tmp_path / "test_rag.db")
    db.init_db()
    return db


def test_document_and_chunk_lifecycle(tmp_path):
    db = _make_db(tmp_path)

    db.create_document("doc_1", "architecture.pdf", page_count=3, status="queued")
    doc = db.get_document("doc_1")
    assert doc is not None
    assert doc["doc_id"] == "doc_1"
    assert doc["file_name"] == "architecture.pdf"
    assert doc["page_count"] == 3
    assert doc["status"] == "queued"

    db.update_document_status(
        "doc_1",
        status="ready",
        processed_pages=3,
        chunk_count=2,
    )
    updated = db.get_document("doc_1")
    assert updated is not None
    assert updated["status"] == "ready"
    assert updated["processed_pages"] == 3
    assert updated["chunk_count"] == 2
    assert updated["page_count"] == 3

    docs = db.list_documents()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == "doc_1"

    chunks = [
        {"chunk_id": "p1_c0", "page": 1, "text": "System architecture overview.", "char_count": 27},
        {"chunk_id": "p2_c0", "page": 2, "text": "SQLite WAL mode improves concurrency.", "char_count": 37},
    ]
    rowids = db.insert_chunks_batch("doc_1", chunks)
    assert len(rowids) == 2

    fetched = db.get_chunks_by_rowids(rowids)
    assert set(fetched.keys()) == set(rowids)
    for rid in rowids:
        assert fetched[rid]["is_deleted"] == 0
        assert fetched[rid]["document_id"] == "doc_1"
        assert fetched[rid]["file_name"] == "architecture.pdf"

    assert db.delete_document("doc_1") is True
    assert db.delete_document("doc_1") is False
    assert db.get_document("doc_1") is None
    assert db.list_documents() == []
    assert db.get_chunks_by_rowids(rowids) == {}

    db.close()


def test_bm25_search_and_special_chars(tmp_path):
    db = _make_db(tmp_path)

    db.create_document("doc_cpp", "cpp_guide.pdf", page_count=2, status="ready")
    db.create_document("doc_py", "fastapi_guide.pdf", page_count=1, status="ready")

    db.insert_chunks_batch(
        "doc_cpp",
        [
            {"chunk_id": "p1_c0", "page": 1, "text": "Configure C++ API-key headers for authentication."},
            {"chunk_id": "p2_c0", "page": 2, "text": "Memory safety in modern systems programming."},
        ],
    )
    db.insert_chunks_batch(
        "doc_py",
        [
            {"chunk_id": "p1_c0", "page": 1, "text": "FastAPI routing and dependency injection."},
        ],
    )

    try:
        results = db.search_bm25('C++ "API-key" OR NOT')
    except sqlite3.OperationalError as exc:
        pytest.fail(f"search_bm25 raised OperationalError on special characters: {exc}")

    assert len(results) >= 1
    assert results[0]["document_id"] == "doc_cpp"
    assert results[0]["file_name"] == "cpp_guide.pdf"
    assert "API-key" in results[0]["text"]

    # Scoped search to doc_py should exclude doc_cpp chunks
    scoped = db.search_bm25("FastAPI routing", document_ids=["doc_py"], limit=5)
    assert len(scoped) == 1
    assert scoped[0]["document_id"] == "doc_py"

    # Empty or punctuation-only queries must not raise OperationalError
    assert db.search_bm25("") == []
    assert db.search_bm25("??? +++ --- \"\"") == []
    assert db.search_bm25("OR AND NOT NEAR") == []

    # Deleted document chunks must not appear in BM25 results
    db.delete_document("doc_cpp")
    after_delete = db.search_bm25('C++ "API-key"')
    assert all(r["document_id"] != "doc_cpp" for r in after_delete)

    db.close()


def test_conversations_and_messages_crud(tmp_path):
    db = _make_db(tmp_path)

    db.create_conversation("conv_1", "Architecture Q&A", "doc_1")
    convs = db.list_conversations()
    assert len(convs) == 1
    assert convs[0]["conversation_id"] == "conv_1"
    assert convs[0]["title"] == "Architecture Q&A"
    assert convs[0]["document_scope"] == "doc_1"

    msg1_id = db.add_message("conv_1", "user", "How is data persisted?")
    sources = [{"page": 2, "snippet": "SQLite WAL mode", "score": 0.91}]
    msg2_id = db.add_message("conv_1", "assistant", "It uses SQLite with WAL mode.", sources=sources)
    assert msg2_id > msg1_id

    messages = db.get_messages("conv_1", limit=20)
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[0]["sources"] is None
    assert messages[1]["role"] == "assistant"
    assert messages[1]["sources"] == sources

    conv = db.get_conversation("conv_1")
    assert conv is not None
    assert conv["conversation_id"] == "conv_1"
    assert len(conv["messages"]) == 2
    assert conv["messages"][1]["sources"] == sources

    assert db.delete_conversation("conv_1") is True
    assert db.delete_conversation("conv_1") is False
    assert db.get_conversation("conv_1") is None
    assert db.get_messages("conv_1") == []

    db.close()


def test_section_summaries_and_semantic_cache(tmp_path):
    db = _make_db(tmp_path)

    db.create_document("doc_1", "manual.pdf", page_count=10, status="ready")
    db.create_document("doc_10", "appendix.pdf", page_count=4, status="ready")

    db.insert_section_summaries(
        "doc_1",
        [
            {"section_index": 0, "start_page": 1, "end_page": 5, "title": "Intro", "summary": "Covers setup."},
            {"section_index": 1, "start_page": 6, "end_page": 10, "title": "Usage", "summary": "Covers CLI."},
        ],
    )
    summaries = db.get_section_summaries(document_ids=["doc_1"], limit=12)
    assert len(summaries) == 2
    assert summaries[0]["title"] == "Intro"
    assert summaries[1]["end_page"] == 10

    now = time.time()
    db.insert_cache_entry(
        scope_key="doc_1",
        query_text="How to setup?",
        embedding_bytes=b"\x01\x02\x03\x04",
        answer="Follow the setup section.",
        sources=[{"page": 1, "snippet": "Covers setup.", "score": 0.95}],
    )
    db.insert_cache_entry(
        scope_key="doc_10",
        query_text="What is in appendix?",
        embedding_bytes=b"\x05\x06\x07\x08",
        answer="Extra tables.",
        sources=[],
    )

    entries = db.get_cache_entries("doc_1", min_created_at=now - 60)
    assert len(entries) == 1
    assert entries[0]["query_text"] == "How to setup?"
    assert entries[0]["embedding_bytes"] == b"\x01\x02\x03\x04"

    # Invalidating doc_1 must remove doc_1 cache but keep doc_10 cache
    db.invalidate_cache_for_document("doc_1")
    assert db.get_cache_entries("doc_1", min_created_at=0.0) == []
    assert len(db.get_cache_entries("doc_10", min_created_at=0.0)) == 1

    db.close()


def test_get_section_summaries_multi_doc_stride_sampling(tmp_path):
    db = _make_db(tmp_path)
    db.create_document("doc_a", "a.pdf", page_count=30, status="ready")
    db.create_document("doc_b", "b.pdf", page_count=30, status="ready")

    for doc_id in ("doc_a", "doc_b"):
        db.insert_section_summaries(
            doc_id,
            [
                {
                    "section_index": i,
                    "start_page": i * 2 + 1,
                    "end_page": i * 2 + 2,
                    "title": f"Section {i}",
                    "summary": f"{doc_id} summary {i}",
                }
                for i in range(15)
            ],
        )

    sampled = db.get_section_summaries(document_ids=["doc_a", "doc_b"], limit=6)
    assert len(sampled) == 6
    doc_a_items = [s for s in sampled if s["document_id"] == "doc_a"]
    doc_b_items = [s for s in sampled if s["document_id"] == "doc_b"]
    assert len(doc_a_items) == 3
    assert len(doc_b_items) == 3
    # Start, middle, end section indices (0, 7, 14)
    assert [s["section_index"] for s in doc_a_items] == [0, 7, 14]
    assert [s["section_index"] for s in doc_b_items] == [0, 7, 14]

    db.close()
