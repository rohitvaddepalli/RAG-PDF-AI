"""Integration tests for FastAPI endpoints."""

import json
from unittest.mock import patch
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import _resolve_document_pdf_path, app
from app.services.db_service import db_service
from app.services.embedding_service import embedding_service
from app.services.retrieval_service import document_store


@pytest.fixture(scope="module", autouse=True)
def init_test_embedding_model():
    embedding_service.load_model()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "DB_PATH", tmp_path / "rag.db")
    monkeypatch.setattr(settings, "PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(settings, "HNSW_DIR", tmp_path / "hnsw")

    db_service.close()
    document_store._initialized = False
    document_store._vectors = None
    document_store._rowids = np.empty((0,), dtype=np.int64)

    with TestClient(app) as test_client:
        yield test_client

    db_service.close()
    document_store._initialized = False
    document_store._vectors = None
    document_store._rowids = np.empty((0,), dtype=np.int64)


def create_dummy_pdf(content: str = "FastAPI powers high performance REST APIs.") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), content)
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["embedding_model_loaded"] is True
    assert "documents_in_memory" in data


def test_upload_invalid_file_type(client):
    files = {"file": ("test.txt", b"plain text", "text/plain")}
    response = client.post("/api/upload", files=files)
    assert response.status_code == 400
    assert "Invalid file type" in response.json()["detail"]


def test_upload_empty_file(client):
    files = {"file": ("empty.pdf", b"", "application/pdf")}
    response = client.post("/api/upload", files=files)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_valid_pdf(client):
    pdf_bytes = create_dummy_pdf("FastAPI and SentenceTransformers work seamlessly together.")
    files = {"file": ("document.pdf", pdf_bytes, "application/pdf")}
    response = client.post("/api/upload", files=files)
    assert response.status_code == 201
    data = response.json()
    assert "document_id" in data
    assert data["page_count"] == 1
    assert data["chunk_count"] >= 1
    assert data["file_name"] == "document.pdf"


def test_ask_missing_document(client):
    response = client.post("/api/ask", json={
        "document_id": "non_existent_doc",
        "question": "What is FastAPI?",
    })
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_ask_empty_question(client):
    pdf_bytes = create_dummy_pdf("Machine learning models.")
    upload_res = client.post("/api/upload", files={"file": ("ml.pdf", pdf_bytes, "application/pdf")})
    doc_id = upload_res.json()["document_id"]

    response = client.post("/api/ask", json={
        "document_id": doc_id,
        "question": "   ",
    })
    assert response.status_code == 400


def test_ask_below_threshold_returns_fallback_without_llm(client):
    pdf_bytes = create_dummy_pdf("Ingredients: Flour, sugar, butter, and vanilla extract for baking cakes.")
    upload_res = client.post("/api/upload", files={"file": ("recipe.pdf", pdf_bytes, "application/pdf")})
    doc_id = upload_res.json()["document_id"]

    with patch("app.services.llm_service.llm_service.generate_answer") as mock_llm:
        response = client.post("/api/ask", json={
            "document_id": doc_id,
            "question": "What are quantum gravity tensor fluctuations in astrophysical black holes?",
            "top_k": 4,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "I couldn't find this in the document"
        assert data["sources"] == []
        mock_llm.assert_not_called()


def test_ask_with_match_calls_llm(client):
    pdf_bytes = create_dummy_pdf("Antigravity AI is an autonomous agentic system created by Google.")
    upload_res = client.post("/api/upload", files={"file": ("agent.pdf", pdf_bytes, "application/pdf")})
    doc_id = upload_res.json()["document_id"]

    with patch("app.services.llm_service.llm_service.generate_answer", return_value="Antigravity is an AI agent system by Google.") as mock_llm:
        response = client.post("/api/ask", json={
            "document_id": doc_id,
            "question": "What is Antigravity AI?",
            "top_k": 4,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Antigravity is an AI agent system by Google."
        assert len(data["sources"]) > 0
        assert data["sources"][0]["page"] == 1
        mock_llm.assert_called_once()


def test_ask_overview_question_calls_llm(client):
    pdf_bytes = create_dummy_pdf("Quarterly engineering report covering latency, uptime, and deployment goals.")
    upload_res = client.post("/api/upload", files={"file": ("report.pdf", pdf_bytes, "application/pdf")})
    doc_id = upload_res.json()["document_id"]

    for question in [
        "What is this pdf about",
        "Summarize the key takeaways and main points.",
    ]:
        with patch("app.services.llm_service.llm_service.generate_answer", return_value="Engineering report summary.") as mock_llm:
            response = client.post("/api/ask", json={
                "document_id": doc_id,
                "question": question,
                "top_k": 4,
            })
            assert response.status_code == 200
            data = response.json()
            assert data["answer"] == "Engineering report summary."
            assert len(data["sources"]) > 0
            mock_llm.assert_called_once()


def _parse_sse_events(raw_text: str):
    """Parse SSE text into a list of `(event_name, data_dict)` tuples."""
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_documents_list_file_and_delete(client):
    pdf_bytes = create_dummy_pdf("Document lifecycle test content.")
    upload_res = client.post(
        "/api/upload",
        files={"file": ("lifecycle.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    doc_id = upload_data["document_id"]
    assert upload_data["status"] == "completed"

    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert any(d["document_id"] == doc_id and d["status"] == "completed" for d in docs)

    file_res = client.get(f"/api/documents/{doc_id}/file")
    assert file_res.status_code == 200
    assert file_res.headers["content-type"].startswith("application/pdf")
    assert file_res.content.startswith(b"%PDF-")

    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "document_id": doc_id}

    assert client.get(f"/api/documents/{doc_id}/file").status_code == 404
    assert all(d["document_id"] != doc_id for d in client.get("/api/documents").json())


def test_async_upload_and_409_while_processing(client, monkeypatch):
    enqueued = []
    monkeypatch.setattr(
        "app.services.ingestion_service.ingestion_service.enqueue_document",
        lambda doc_id, pdf_path: enqueued.append((doc_id, pdf_path)),
    )

    pdf_bytes = create_dummy_pdf("Async upload test content.")
    upload_res = client.post(
        "/api/upload?async=true",
        files={"file": ("async_doc.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 202
    upload_data = upload_res.json()
    doc_id = upload_data["document_id"]
    assert upload_data["status"] == "processing"
    assert len(enqueued) == 1

    status_res = client.get(f"/api/documents/{doc_id}/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["document_id"] == doc_id
    assert status_data["status"] == "processing"

    ask_res = client.post(
        "/api/ask",
        json={"document_id": doc_id, "question": "What is in this document?"},
    )
    assert ask_res.status_code == 409

    stream_res = client.post(
        "/api/ask/stream",
        json={"document_id": doc_id, "question": "What is in this document?"},
    )
    assert stream_res.status_code == 409


def test_ask_stream_and_conversation_persistence(client, monkeypatch):
    pdf_bytes = create_dummy_pdf("Antigravity AI is an autonomous agentic system created by Google.")
    upload_res = client.post(
        "/api/upload",
        files={"file": ("stream.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]

    monkeypatch.setattr(
        "app.services.llm_service.llm_service.stream_answer",
        lambda **kwargs: iter(["Antigravity ", "streams ", "answers."]),
    )

    stream_res = client.post(
        "/api/ask/stream",
        json={"document_id": doc_id, "question": "What is Antigravity AI?"},
    )
    assert stream_res.status_code == 200
    assert stream_res.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse_events(stream_res.text)
    event_names = [name for name, _ in events]
    assert "meta" in event_names
    assert "token" in event_names
    assert "done" in event_names

    meta_payload = next(data for name, data in events if name == "meta")
    conv_id = meta_payload["conversation_id"]
    assert conv_id
    assert len(meta_payload["sources"]) > 0
    assert meta_payload["cached"] is False

    streamed_text = "".join(data["text"] for name, data in events if name == "token")
    assert streamed_text == "Antigravity streams answers."

    done_payload = next(data for name, data in events if name == "done")
    assert done_payload["answer"] == "Antigravity streams answers."
    assert done_payload["conversation_id"] == conv_id

    convs_res = client.get("/api/conversations")
    assert convs_res.status_code == 200
    convs = convs_res.json()
    assert any(c["conversation_id"] == conv_id and c["message_count"] == 2 for c in convs)

    detail_res = client.get(f"/api/conversations/{conv_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["conversation_id"] == conv_id
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][1]["role"] == "assistant"
    assert detail["messages"][1]["content"] == "Antigravity streams answers."

    del_conv_res = client.delete(f"/api/conversations/{conv_id}")
    assert del_conv_res.status_code == 200
    assert del_conv_res.json() == {"deleted": True, "conversation_id": conv_id}
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404


@pytest.mark.parametrize(
    "malicious_id",
    [
        "bad.id",
        "foo..bar",
        "..%5Csecret",
        "doc%20with%20spaces",
    ],
)
def test_document_file_and_delete_reject_invalid_document_ids(client, malicious_id):
    file_res = client.get(f"/api/documents/{malicious_id}/file")
    assert file_res.status_code == 400
    assert "invalid document id" in file_res.json()["detail"].lower()

    del_res = client.delete(f"/api/documents/{malicious_id}")
    assert del_res.status_code == 400
    assert "invalid document id" in del_res.json()["detail"].lower()


@pytest.mark.parametrize(
    "malicious_id",
    [
        "",
        "..",
        "../../etc/passwd",
        "..\\..\\secret",
        "sub/doc",
    ],
)
def test_resolve_document_pdf_path_rejects_traversal_inputs(malicious_id):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        _resolve_document_pdf_path(malicious_id)
    assert exc_info.value.status_code == 400


def test_document_file_and_delete_reject_resolved_path_outside_pdf_dir(client, tmp_path, monkeypatch):
    outside_file = tmp_path / "outside.pdf"
    outside_file.write_bytes(b"%PDF-1.4 outside")

    pdf_bytes = create_dummy_pdf("Containment test content.")
    upload_res = client.post(
        "/api/upload",
        files={"file": ("containment.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]

    real_realpath = __import__("os").path.realpath

    def fake_realpath(path):
        if str(path).endswith(f"{doc_id}.pdf"):
            return str(outside_file)
        return real_realpath(path)

    monkeypatch.setattr("app.main.os.path.realpath", fake_realpath)

    file_res = client.get(f"/api/documents/{doc_id}/file")
    assert file_res.status_code == 400
    assert "invalid document file path" in file_res.json()["detail"].lower()

    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 400
    assert "invalid document file path" in del_res.json()["detail"].lower()
    assert outside_file.exists()


def test_sync_upload_cleans_up_pdf_when_chunk_pages_fails(tmp_path, monkeypatch):
    from app.main import _process_upload_sync

    pdf_dir = tmp_path / "pdfs"
    monkeypatch.setattr(settings, "PDF_DIR", pdf_dir)
    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 100)

    pdf_bytes = create_dummy_pdf("Valid PDF bytes for chunk cleanup test.")
    with pytest.raises(ValueError, match="chunk_overlap"):
        _process_upload_sync("invalid_config.pdf", pdf_bytes, async_mode=False)

    assert list(pdf_dir.glob("*.pdf")) == []


def test_sync_upload_logs_cleanup_oserror_and_reraises_chunk_error(tmp_path, monkeypatch, caplog):
    from pathlib import Path
    from app.main import _process_upload_sync

    pdf_dir = tmp_path / "pdfs"
    monkeypatch.setattr(settings, "PDF_DIR", pdf_dir)
    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 100)

    def fail_unlink(self, missing_ok=False):
        raise OSError("file locked")

    monkeypatch.setattr(Path, "unlink", fail_unlink)

    pdf_bytes = create_dummy_pdf("Valid PDF bytes for unlink OSError test.")
    with caplog.at_level("WARNING", logger="app.main"):
        with pytest.raises(ValueError, match="chunk_overlap"):
            _process_upload_sync("locked_cleanup.pdf", pdf_bytes, async_mode=False)

    assert "file locked" in caplog.text
