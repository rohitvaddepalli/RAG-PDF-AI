"""Local extractive section summarization and async batched PDF ingestion worker."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.services.chunking_service import chunk_pages
from app.services.db_service import DatabaseService, db_service
from app.services.embedding_service import EmbeddingService, embedding_service
from app.services.pdf_service import iter_pdf_page_batches
from app.services.retrieval_service import DocumentStore, document_store

logger = logging.getLogger(__name__)

_PDF_BATCH_SIZE = 25
_EMBED_SUB_BATCH_SIZE = 64
_DEFAULT_SUMMARY_MAX_CHARS = 1200

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "there", "these", "they", "this", "to", "was", "were",
    "will", "with", "which", "while", "you", "your",
})


def _truncate_at_word_boundary(text: str, max_chars: int) -> str:
    """Truncate text to at most `max_chars` characters on a clean boundary."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    cutoff = text.rfind(" ", 0, max_chars - 3)
    if cutoff <= int(max_chars * 0.5):
        cutoff = max_chars - 3
    return text[:cutoff].rstrip() + "..."


def _extract_sentences(pages: List[Dict[str, Any]]) -> List[Tuple[int, str]]:
    """Split page texts into ordered `(order_idx, sentence)` pairs."""
    sentences: List[Tuple[int, str]] = []
    order_idx = 0
    for page in pages:
        raw_text = str(page.get("text", "") or "")
        normalized = re.sub(r"\s+", " ", raw_text).strip()
        if not normalized:
            continue
        parts = re.split(r"(?<=[.!?])\s+", normalized)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append((order_idx, cleaned))
                order_idx += 1
    return sentences


def _tokenize_content_words(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens excluding stopwords and 1-char words."""
    return [
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+", text)
        if len(token) > 1 and token.lower() not in _STOPWORDS
    ]


def _score_sentence(
    sentence: str,
    order_index: int,
    total_sentences: int,
    term_freq: Counter,
    max_freq: int,
) -> float:
    """Score a sentence by normalized term frequency, lead position, and minimum length."""
    words = _tokenize_content_words(sentence)
    if not words:
        return 0.0
    tf_score = sum(term_freq[word] / max_freq for word in words) / (len(words) ** 0.5)
    # Slight positional preference for early topic sentences in the window.
    lead_bonus = 0.15 * (1.0 - (order_index / max(total_sentences, 1)))
    length_penalty = 0.5 if len(sentence) < 25 else 1.0
    return (tf_score + lead_bonus) * length_penalty


def _select_sentences_within_budget(
    scored_sentences: List[Tuple[float, int, str]],
    max_chars: int,
) -> List[Tuple[int, str]]:
    """Greedily pick highest-scoring unique sentences without exceeding `max_chars`."""
    selected: List[Tuple[int, str]] = []
    seen_lowercase = set()
    used_chars = 0

    for _, order_index, sentence in scored_sentences:
        dedupe_key = sentence.lower()
        if dedupe_key in seen_lowercase:
            continue

        candidate = sentence
        if not selected and len(candidate) > max_chars:
            candidate = _truncate_at_word_boundary(candidate, max_chars)

        separator_len = 1 if selected else 0
        if used_chars + separator_len + len(candidate) > max_chars:
            continue

        seen_lowercase.add(dedupe_key)
        selected.append((order_index, candidate))
        used_chars += separator_len + len(candidate)

        if used_chars >= max_chars:
            break

    return selected


def build_section_summary(
    pages: List[Dict[str, Any]],
    max_chars: int = _DEFAULT_SUMMARY_MAX_CHARS,
) -> Dict[str, Any]:
    """
    Build a bounded extractive summary for a contiguous window of PDF pages.

    Uses local term-frequency sentence scoring without external LLM calls.
    """
    if not pages:
        return {"start_page": 0, "end_page": 0, "summary_text": ""}

    start_page = int(pages[0].get("page_number", 1))
    end_page = int(pages[-1].get("page_number", start_page))

    sentences = _extract_sentences(pages)
    if not sentences:
        return {"start_page": start_page, "end_page": end_page, "summary_text": ""}

    all_words = [
        word
        for _, sentence in sentences
        for word in _tokenize_content_words(sentence)
    ]
    term_freq = Counter(all_words)
    max_freq = max(term_freq.values(), default=1)
    total_sentences = len(sentences)

    scored_sentences = [
        (
            _score_sentence(sentence, order_index, total_sentences, term_freq, max_freq),
            order_index,
            sentence,
        )
        for order_index, sentence in sentences
    ]
    scored_sentences.sort(key=lambda item: (-item[0], item[1]))

    selected = _select_sentences_within_budget(scored_sentences, max_chars)
    if not selected:
        first_sentence = _truncate_at_word_boundary(sentences[0][1], max_chars)
        return {
            "start_page": start_page,
            "end_page": end_page,
            "summary_text": first_sentence,
        }

    # Restore original reading order before joining.
    selected.sort(key=lambda item: item[0])
    summary_text = " ".join(sentence for _, sentence in selected)
    return {
        "start_page": start_page,
        "end_page": end_page,
        "summary_text": _truncate_at_word_boundary(summary_text, max_chars),
    }


class IngestionService:
    """Thread-pool worker orchestrating batched PDF extraction, chunking, embedding, and indexing."""

    def __init__(
        self,
        db: Optional[DatabaseService] = None,
        store: Optional[DocumentStore] = None,
        embedder: Optional[EmbeddingService] = None,
        max_workers: int = 2,
    ) -> None:
        self._db: DatabaseService = db if db is not None else db_service
        self._store: DocumentStore = store if store is not None else document_store
        self._embedder: EmbeddingService = embedder if embedder is not None else embedding_service
        self._max_workers = max(1, int(max_workers))
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="rag-ingestion",
        )
        self._state_lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._active_events: Dict[str, threading.Event] = {}

    def enqueue_document(self, doc_id: str, pdf_path: str) -> None:
        """Schedule asynchronous background ingestion for a persisted PDF file."""
        self._executor.submit(self.ingest_document_sync, doc_id, pdf_path)

    def cancel_document(self, doc_id: str, timeout: float = 2.0) -> bool:
        """Signal cancellation for an in-flight ingestion and wait up to `timeout` seconds."""
        with self._state_lock:
            cancel_event = self._cancel_events.setdefault(doc_id, threading.Event())
            cancel_event.set()
            done_event = self._active_events.get(doc_id)
        if done_event is not None:
            return done_event.wait(timeout=timeout)
        return True

    def _is_cancelled(self, doc_id: str) -> bool:
        if self._shutdown_event.is_set():
            return True
        with self._state_lock:
            ev = self._cancel_events.get(doc_id)
            return bool(ev is not None and ev.is_set())

    def shutdown(self, wait: bool = True) -> None:
        """Signal cancellation to active workers and shut down the background thread pool."""
        self._shutdown_event.set()
        with self._state_lock:
            for ev in self._cancel_events.values():
                ev.set()
        self._executor.shutdown(wait=wait)

    def _encode_in_sub_batches(self, texts: List[str]) -> np.ndarray:
        """Encode chunk texts in bounded sub-batches of 64 to keep memory flat."""
        parts: List[np.ndarray] = []
        for start in range(0, len(texts), _EMBED_SUB_BATCH_SIZE):
            sub_texts = texts[start : start + _EMBED_SUB_BATCH_SIZE]
            parts.append(np.asarray(self._embedder.encode_texts(sub_texts), dtype=np.float32))
        if len(parts) == 1:
            return parts[0]
        return np.vstack(parts)

    def _persist_section_window(
        self,
        doc_id: str,
        section_index: int,
        pages: List[Dict[str, Any]],
    ) -> int:
        """Generate and store one section summary; return 1 if inserted else 0."""
        summary = build_section_summary(pages)
        if not summary["summary_text"]:
            return 0

        self._db.insert_section_summaries(
            doc_id,
            [
                {
                    "section_index": section_index,
                    "start_page": summary["start_page"],
                    "end_page": summary["end_page"],
                    "title": f"Pages {summary['start_page']}-{summary['end_page']}",
                    "summary": summary["summary_text"],
                }
            ],
        )
        return 1

    def _cleanup_partial_state(
        self,
        doc_id: str,
        file_name: str,
        page_count: int,
        recreate_failed: bool = True,
    ) -> None:
        """Remove partial chunks/vectors/summaries, optionally keeping a failed document record."""
        try:
            if hasattr(self._store, "delete_document"):
                self._store.delete_document(doc_id)
            else:
                self._db.delete_document(doc_id)
        except Exception:
            logger.exception("Failed to clean up partial ingestion data for %s", doc_id)

        if recreate_failed and self._db.get_document(doc_id) is None:
            self._db.create_document(
                doc_id=doc_id,
                file_name=file_name,
                page_count=page_count,
                status="failed",
            )

    def _prepare_document_record(self, doc_id: str, pdf_path: str) -> str:
        """Ensure the document row exists in 'processing' state and return its file name."""
        self._db.init_db()
        existing = self._db.get_document(doc_id)
        file_name = existing["file_name"] if existing else Path(pdf_path).name

        if existing is None:
            self._db.create_document(
                doc_id=doc_id,
                file_name=file_name,
                page_count=0,
                status="processing",
            )
        else:
            self._db.update_document_status(
                doc_id=doc_id,
                status="processing",
                processed_pages=0,
                chunk_count=0,
            )
        return file_name

    def _flush_summary_windows(
        self,
        doc_id: str,
        summary_buffer: List[Dict[str, Any]],
        window_size: int,
        next_section_index: int,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """Persist every full summary window in `summary_buffer` and return leftovers."""
        inserted = 0
        while len(summary_buffer) >= window_size:
            window_pages = summary_buffer[:window_size]
            summary_buffer = summary_buffer[window_size:]
            inserted += self._persist_section_window(
                doc_id, next_section_index, window_pages
            )
            next_section_index += 1
        return summary_buffer, next_section_index, inserted

    def _finish_cancelled(
        self,
        doc_id: str,
        file_name: str,
        page_count: int,
        processed_pages: int,
        has_partial_writes: bool,
    ) -> Dict[str, Any]:
        """Clean up partial data written before cancellation and return a cancelled result."""
        if has_partial_writes:
            self._cleanup_partial_state(
                doc_id, file_name, page_count, recreate_failed=False
            )
        return {
            "document_id": doc_id,
            "status": "cancelled",
            "page_count": page_count,
            "processed_pages": processed_pages,
            "chunk_count": 0,
        }

    def ingest_document_sync(self, doc_id: str, pdf_path: str) -> Dict[str, Any]:
        """Run the full batched ingestion pipeline synchronously and return the final status."""
        done_event = threading.Event()
        with self._state_lock:
            self._cancel_events.setdefault(doc_id, threading.Event())
            self._active_events[doc_id] = done_event

        total_pages = 0
        processed_pages = 0
        total_chunks = 0
        summaries_inserted = 0
        section_index = 0
        window_size = max(1, int(settings.SECTION_SUMMARY_WINDOW))
        summary_buffer: List[Dict[str, Any]] = []
        file_name = Path(pdf_path).name

        try:
            if self._is_cancelled(doc_id):
                return self._finish_cancelled(doc_id, file_name, 0, 0, False)

            file_name = self._prepare_document_record(doc_id, pdf_path)

            for doc_total_pages, batch_pages in iter_pdf_page_batches(
                pdf_path,
                batch_size=_PDF_BATCH_SIZE,
            ):
                if self._is_cancelled(doc_id):
                    return self._finish_cancelled(
                        doc_id, file_name, total_pages, processed_pages,
                        has_partial_writes=(total_chunks > 0 or summaries_inserted > 0),
                    )

                if total_pages == 0:
                    total_pages = int(doc_total_pages)

                batch_chunks = chunk_pages(
                    batch_pages,
                    chunk_size=settings.CHUNK_SIZE,
                    chunk_overlap=settings.CHUNK_OVERLAP,
                )
                if batch_chunks:
                    texts = [chunk["text"] for chunk in batch_chunks]
                    embeddings = self._encode_in_sub_batches(texts)
                    self._store.add_chunks_batch(
                        doc_id, batch_chunks, embeddings, persist=False
                    )
                    total_chunks += len(batch_chunks)

                if self._is_cancelled(doc_id):
                    return self._finish_cancelled(
                        doc_id, file_name, total_pages, processed_pages,
                        has_partial_writes=(total_chunks > 0 or summaries_inserted > 0),
                    )

                summary_buffer.extend(batch_pages)
                summary_buffer, section_index, newly_inserted = self._flush_summary_windows(
                    doc_id, summary_buffer, window_size, section_index
                )
                summaries_inserted += newly_inserted

                processed_pages += len(batch_pages)
                self._db.update_document_status(
                    doc_id=doc_id,
                    status="processing",
                    processed_pages=processed_pages,
                    page_count=total_pages,
                    chunk_count=total_chunks,
                )

            if self._is_cancelled(doc_id):
                return self._finish_cancelled(
                    doc_id, file_name, total_pages, processed_pages,
                    has_partial_writes=(total_chunks > 0 or summaries_inserted > 0),
                )

            if summary_buffer:
                summaries_inserted += self._persist_section_window(
                    doc_id, section_index, summary_buffer
                )

            if total_chunks > 0 and hasattr(self._store, "save_index"):
                self._store.save_index()

            self._db.update_document_status(
                doc_id=doc_id,
                status="completed",
                processed_pages=processed_pages,
                page_count=total_pages,
                chunk_count=total_chunks,
            )
            return {
                "document_id": doc_id,
                "status": "completed",
                "page_count": total_pages,
                "processed_pages": processed_pages,
                "chunk_count": total_chunks,
                "section_count": summaries_inserted,
            }
        except Exception as error:
            if self._is_cancelled(doc_id):
                return self._finish_cancelled(
                    doc_id, file_name, total_pages, processed_pages,
                    has_partial_writes=(total_chunks > 0 or summaries_inserted > 0),
                )

            error_message = str(error).strip() or error.__class__.__name__
            logger.exception("Document ingestion failed for %s: %s", doc_id, error_message)

            if total_chunks > 0 or summaries_inserted > 0:
                self._cleanup_partial_state(doc_id, file_name, total_pages)

            self._db.update_document_status(
                doc_id=doc_id,
                status="failed",
                processed_pages=0,
                page_count=total_pages,
                chunk_count=0,
                error_message=error_message,
            )
            return {
                "document_id": doc_id,
                "status": "failed",
                "page_count": total_pages,
                "processed_pages": 0,
                "chunk_count": 0,
                "error_message": error_message,
            }
        finally:
            done_event.set()
            with self._state_lock:
                self._active_events.pop(doc_id, None)
                self._cancel_events.pop(doc_id, None)


ingestion_service = IngestionService()
