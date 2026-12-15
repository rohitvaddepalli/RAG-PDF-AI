"""Unit tests for pdf_service."""

import pytest
import fitz
from app.services.pdf_service import (
    PDFExtractionError,
    _run_ocr_on_page,
    extract_pages_from_pdf_bytes,
    iter_pdf_page_batches,
)


def create_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 50), text)
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


def test_extract_pages_success():
    pdf_bytes = create_sample_pdf_bytes([
        "Page 1: Introduction to Retrieval-Augmented Generation.",
        "Page 2: Vector embeddings and cosine similarity retrieval.",
    ])
    pages = extract_pages_from_pdf_bytes(pdf_bytes)
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert "Retrieval-Augmented" in pages[0]["text"]
    assert pages[1]["page_number"] == 2
    assert "Vector embeddings" in pages[1]["text"]


def test_extract_empty_bytes_raises_error():
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_pages_from_pdf_bytes(b"")


def test_extract_corrupted_pdf_raises_error():
    with pytest.raises(PDFExtractionError, match="Corrupted or invalid"):
        extract_pages_from_pdf_bytes(b"Not a valid PDF file content")


def test_scanned_zero_text_pdf_raises_error():
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.write()
    doc.close()

    with pytest.raises(PDFExtractionError, match="Scanned or image-only"):
        extract_pages_from_pdf_bytes(pdf_bytes)


def test_scanned_pdf_uses_ocr_fallback(monkeypatch):
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.write()
    doc.close()

    monkeypatch.setattr(
        "app.services.pdf_service._run_ocr_on_page",
        lambda page: "Scanned invoice total $420",
    )

    pages = extract_pages_from_pdf_bytes(pdf_bytes)
    assert pages == [{"page_number": 1, "text": "Scanned invoice total $420"}]


def test_scanned_pdf_empty_ocr_raises(monkeypatch):
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.write()
    doc.close()

    monkeypatch.setattr(
        "app.services.pdf_service._run_ocr_on_page",
        lambda page: "",
    )

    with pytest.raises(PDFExtractionError, match="Scanned or image-only"):
        extract_pages_from_pdf_bytes(pdf_bytes)


def test_iter_pdf_page_batches(tmp_path):
    pdf_path = tmp_path / "five_pages.pdf"
    pdf_bytes = create_sample_pdf_bytes([
        "Page 1 text",
        "Page 2 text",
        "Page 3 text",
        "Page 4 text",
        "Page 5 text",
    ])
    pdf_path.write_bytes(pdf_bytes)

    batches = list(iter_pdf_page_batches(str(pdf_path), batch_size=2))
    assert len(batches) == 3
    assert batches[0][0] == 5
    assert [len(b[1]) for b in batches] == [2, 2, 1]
    assert [p["page_number"] for _, batch in batches for p in batch] == [1, 2, 3, 4, 5]


def test_iter_pdf_page_batches_empty_ocr_raises(tmp_path, monkeypatch):
    doc = fitz.open()
    doc.new_page()
    pdf_path = tmp_path / "blank.pdf"
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr("app.services.pdf_service._run_ocr_on_page", lambda page: "")

    with pytest.raises(PDFExtractionError, match="Scanned or image-only"):
        list(iter_pdf_page_batches(str(pdf_path), batch_size=25))


def test_iter_pdf_page_batches_validation_errors(tmp_path):
    with pytest.raises(PDFExtractionError, match="not found"):
        iter_pdf_page_batches(str(tmp_path / "missing.pdf"))

    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")
    with pytest.raises(PDFExtractionError, match="empty"):
        iter_pdf_page_batches(str(empty_path))

    bad_path = tmp_path / "bad.pdf"
    bad_path.write_bytes(b"not a pdf")
    with pytest.raises(PDFExtractionError, match="Corrupted or invalid"):
        iter_pdf_page_batches(str(bad_path))

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Secret")
    enc_path = tmp_path / "encrypted.pdf"
    doc.save(
        str(enc_path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    doc.close()
    with pytest.raises(PDFExtractionError, match="password-protected"):
        iter_pdf_page_batches(str(enc_path))


def test_run_ocr_on_page_extracts_and_joins_lines(monkeypatch):
    doc = fitz.open()
    page = doc.new_page()
    captured = {}

    def fake_engine(img_bytes):
        captured["is_png"] = isinstance(img_bytes, (bytes, bytearray)) and img_bytes.startswith(b"\x89PNG")
        return (
            [
                [[[0, 0], [10, 0], [10, 10], [0, 10]], "Line one", "0.95"],
                [[[0, 20], [10, 20], [10, 30], [0, 30]], "Line two", "0.92"],
            ],
            [0.1],
        )

    monkeypatch.setattr("app.services.pdf_service._get_ocr_engine", lambda: fake_engine)
    try:
        text = _run_ocr_on_page(page)
        assert captured["is_png"] is True
        assert text == "Line one\nLine two"

        monkeypatch.setattr("app.services.pdf_service._get_ocr_engine", lambda: (lambda _: (None, None)))
        assert _run_ocr_on_page(page) == ""
    finally:
        doc.close()
