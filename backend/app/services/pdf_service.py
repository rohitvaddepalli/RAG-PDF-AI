import os
import threading
from typing import Any, Dict, Iterator, List, Tuple
import fitz

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_ZERO_TEXT_ERROR_MSG = (
    "Scanned or image-only PDF: No extractable text found (including OCR). "
    "Please upload a readable document."
)


class PDFExtractionError(Exception):
    def __init__(self, message: str = "Failed to extract text from PDF.") -> None:
        self.message = message
        super().__init__(message)


def _get_ocr_engine() -> Any:
    """Lazily initialize and return the thread-safe RapidOCR singleton."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _run_ocr_on_page(page: fitz.Page) -> str:
    """Render a PDF page to a 200-DPI PNG and extract text via RapidOCR."""
    pix = page.get_pixmap(dpi=200)
    try:
        png_bytes = pix.tobytes("png")
    finally:
        pix = None

    engine = _get_ocr_engine()
    result, _ = engine(png_bytes)
    if not result:
        return ""
    lines = [str(line[1]) for line in result if len(line) > 1 and line[1]]
    return "\n".join(lines).strip()


def _extract_page_text(page: fitz.Page) -> str:
    """Extract selectable text from a page, falling back to OCR when empty."""
    cleaned = (page.get_text("text", sort=True) or "").strip()
    if not cleaned:
        cleaned = _run_ocr_on_page(page).strip()
    return cleaned


def _validate_opened_doc(doc: fitz.Document) -> int:
    """Validate that an opened PDF document is readable and non-empty."""
    try:
        if doc.is_encrypted:
            raise PDFExtractionError(
                "The uploaded PDF is password-protected and cannot be read."
            )
        total_pages = len(doc)
        if total_pages == 0:
            raise PDFExtractionError("The PDF contains 0 pages.")
        return total_pages
    except Exception:
        doc.close()
        raise


def _iter_doc_page_batches(
    doc: fitz.Document,
    total_pages: int,
    batch_size: int,
) -> Iterator[Tuple[int, List[Dict[str, Any]]]]:
    """Yield `(total_pages, batch_pages)` from an already-validated fitz.Document."""
    batch: List[Dict[str, Any]] = []
    total_words = 0

    try:
        for page_idx, page in enumerate(doc, start=1):
            cleaned = _extract_page_text(page)
            total_words += len(cleaned.split())
            batch.append({
                "page_number": page_idx,
                "text": cleaned,
            })
            if len(batch) >= batch_size:
                if total_words == 0 and page_idx == total_pages:
                    raise PDFExtractionError(_ZERO_TEXT_ERROR_MSG)
                yield total_pages, batch
                batch = []

        if batch:
            if total_words == 0:
                raise PDFExtractionError(_ZERO_TEXT_ERROR_MSG)
            yield total_pages, batch
        elif total_words == 0:
            raise PDFExtractionError(_ZERO_TEXT_ERROR_MSG)
    finally:
        doc.close()


def extract_pages_from_pdf_bytes(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Extract text page by page from PDF raw bytes, using local OCR fallback on 0-word pages.

    Args:
        pdf_bytes: Raw binary content of the PDF file.

    Returns:
        List of dicts: [{"page_number": int, "text": str}]

    Raises:
        PDFExtractionError: If file is empty, corrupted, encrypted, or has no extractable text.
    """
    if not pdf_bytes or len(pdf_bytes) == 0:
        raise PDFExtractionError("The uploaded file is empty (0 bytes).")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        raise PDFExtractionError(f"Corrupted or invalid PDF file: {str(e)}")

    total_pages = _validate_opened_doc(doc)
    pages: List[Dict[str, Any]] = []
    for _, batch in _iter_doc_page_batches(doc, total_pages=total_pages, batch_size=total_pages):
        pages.extend(batch)
    return pages


def iter_pdf_page_batches(
    pdf_path: str,
    batch_size: int = 25,
) -> Iterator[Tuple[int, List[Dict[str, Any]]]]:
    """
    Stream extracted PDF pages in fixed-size batches from a file on disk.

    Args:
        pdf_path: Path to the PDF file on disk.
        batch_size: Maximum number of pages per yielded batch.

    Yields:
        Tuples of `(total_pages, batch_pages)` where each item in `batch_pages`
        is `{"page_number": int, "text": str}`.

    Raises:
        ValueError: If `batch_size` is not positive.
        PDFExtractionError: If the file is missing, empty, corrupted, encrypted,
            has 0 pages, or yields 0 total words even after OCR.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if not pdf_path or not os.path.isfile(pdf_path):
        raise PDFExtractionError(f"PDF file not found: {pdf_path}")
    if os.path.getsize(pdf_path) == 0:
        raise PDFExtractionError("The uploaded file is empty (0 bytes).")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise PDFExtractionError(f"Corrupted or invalid PDF file: {str(e)}")

    total_pages = _validate_opened_doc(doc)
    return _iter_doc_page_batches(doc, total_pages=total_pages, batch_size=batch_size)
