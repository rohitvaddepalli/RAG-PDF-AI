# RAG PDF AI Scaling & Feature Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade RAG PDF AI from a single-PDF, in-memory app to a 100% self-contained, persistent, multi-document Q&A system with ChatGPT/Claude-style conversation history, SSE streaming, local open-source OCR, hybrid HNSW+BM25 search, cross-encoder reranking, async 10k+ page ingestion, semantic caching, and a side-by-side inline PDF viewer.

**Architecture:** All state persists locally under `backend/data/` using SQLite (WAL mode + FTS5 for BM25, documents, chunks, section summaries, conversations/messages, and semantic cache), a disk-persisted `hnswlib` cosine index, and stored PDFs. Ingestion streams pages in batches on a bounded `ThreadPoolExecutor` with local `rapidocr-onnxruntime` OCR fallback and extractive 20-page section summaries. Retrieval fuses HNSW + FTS5 via Reciprocal Rank Fusion, optionally reranks with a local `CrossEncoder`, checks the SQLite semantic cache, rewrites follow-up queries with recent turns, and streams Gemini responses over SSE to a 3-pane React UI (Sidebar | Chat | `pdfjs-dist` PDF Viewer).

**Tech Stack:** FastAPI, Uvicorn, SQLite3 (WAL + FTS5), `hnswlib`, `sentence-transformers` (`all-MiniLM-L6-v2` + `CrossEncoder`), `rapidocr-onnxruntime`, `PyMuPDF` (`fitz`), `google-genai` (`gemini-2.5-flash`), React 19, Vite, `pdfjs-dist`, `pytest`.

**Spec:** [2026-12-14-rag-pdf-ai-improvements-design.md](file:///d:/Projects/RAG%20PDF%20AI/docs/superpowers/specs/2026-12-14-rag-pdf-ai-improvements-design.md)

## Global Constraints

- 100% self-contained on Windows with local/embedded storage under `backend/data/` (no Docker, no external Postgres/Qdrant/Redis, no Celery, no paid vision APIs, no Tesseract system binary).
- Preserve existing groundedness guarantees: out-of-scope non-overview queries below `RELEVANCE_THRESHOLD` (`0.20`) must return `"I couldn't find this in the document"` without calling Gemini.
- Preserve backward compatibility for `POST /api/upload` (`201 Created` synchronous return for PDFs `<= 5 MB` when `?async=true` is not set) and `POST /api/ask` (JSON response).
- Keep LLM context tight (top `4–6` reranked chunks) using `gemini-2.5-flash` at `temperature=0.0`.
- All unit/integration tests must mock `RapidOCR`, `CrossEncoder`, and `google-genai` so `pytest` runs fast and offline.

## Review Focus

- **Processing document queried too early:** Calling `/api/ask` or `/api/ask/stream` on a `document_id` with `status` in `("queued", "processing")` must return `409 Conflict` rather than empty results or `"I couldn't find this in the document"`. (Pinned in Task 7)
- **Corrupted or zero-word PDF even after OCR:** When a PDF has 0 selectable words AND `RapidOCR` extracts 0 words across all pages, ingestion must fail cleanly (`PDFExtractionError` in sync mode; `status="failed"` with `error_message` in async mode). (Pinned in Task 4 & Task 5)
- **Deleted document isolation:** Deleting a document must immediately exclude its chunks from HNSW + FTS5 search, remove its PDF file and summaries, and invalidate semantic cache entries referencing it so deleted content never leaks into future answers. (Pinned in Task 3 & Task 6)
- **FTS5 special-character query injection:** User questions containing punctuation, quotes, hyphens, or boolean operators (e.g., `C++`, `"API-key"`, `OR/NOT`) must be sanitized before `MATCH` in SQLite FTS5 so BM25 search never raises `sqlite3.OperationalError`. (Pinned in Task 2)
- **Cross-encoder / OCR lazy-load & dimension safety:** When `CrossEncoder` is disabled or fails to load, retrieval must fall back to RRF order cleanly; when `hnswlib` index is empty (`0` elements), search must return `[]` without throwing `RuntimeError`. (Pinned in Task 3)

---

### Task 1: Dependencies, Configuration & Gitignore

**Files:**
- Modify: `backend/requirements.txt`
- Modify: `backend/app/config.py`
- Modify: `.gitignore`
- Modify: `frontend/package.json`

**Interfaces:**
- Produces (`backend/app/config.py`): `settings.DATA_DIR`, `settings.DB_PATH`, `settings.PDF_DIR`, `settings.HNSW_DIR`, `settings.MAX_FILE_SIZE_BYTES` (`200 * 1024 * 1024`), `settings.SYNC_UPLOAD_MAX_BYTES` (`5 * 1024 * 1024`), `settings.CANDIDATE_TOP_K` (`24`), `settings.RERANK_TOP_K` (`5`), `settings.ENABLE_RERANKER` (`True`), `settings.RERANKER_MODEL_NAME` (`"cross-encoder/ms-marco-MiniLM-L-6-v2"`), `settings.SEMANTIC_CACHE_THRESHOLD` (`0.95`), `settings.SEMANTIC_CACHE_TTL_SECONDS` (`86400`), `settings.SECTION_SUMMARY_WINDOW` (`20`).

- [ ] **Step 1: Update `backend/requirements.txt`, `.gitignore`, and `backend/app/config.py`**
  - Add `hnswlib>=0.8.0` and `rapidocr-onnxruntime>=1.3.0` to `backend/requirements.txt`.
  - Add `backend/data/` to `.gitignore`.
  - Add the new path and scaling/cache/reranker settings to `Settings` in `backend/app/config.py` (using `pathlib.Path` for `DATA_DIR`, `DB_PATH`, `PDF_DIR`, `HNSW_DIR`, overridable via `RAG_DATA_DIR` env var for clean test isolation).
- [ ] **Step 2: Install Python & npm dependencies**
  - Run: `.\venv\Scripts\pip.exe install hnswlib rapidocr-onnxruntime`
  - Run in `frontend/`: `npm install pdfjs-dist`
- [ ] **Step 3: Verify config imports and package availability**
  - Run: `.\venv\Scripts\python.exe -c "import hnswlib, rapidocr_onnxruntime; from app.config import settings; print(settings.DATA_DIR)"` (from `backend/` or with `PYTHONPATH=backend`).
  - Expected: Prints path without `ImportError`.
- [ ] **Step 4: Commit**
  - `git add backend/requirements.txt backend/app/config.py .gitignore frontend/package.json frontend/package-lock.json`
  - `git commit -m "chore: add hnswlib, rapidocr-onnxruntime, pdfjs-dist, and scaling config"`

---

### Task 2: SQLite Persistence & FTS5 BM25 Layer (`db_service.py`)

**Files:**
- Create: `backend/app/services/db_service.py`
- Test: `backend/tests/test_db_service.py`

**Interfaces:**
- Consumes: `settings.DB_PATH`
- Produces (`DatabaseService`):
  - `init_db() -> None`
  - `create_document(doc_id: str, file_name: str, page_count: int = 0, status: str = "queued") -> None`
  - `update_document_status(doc_id: str, status: str, processed_pages: Optional[int] = None, page_count: Optional[int] = None, chunk_count: Optional[int] = None, error_message: Optional[str] = None) -> None`
  - `get_document(doc_id: str) -> Optional[Dict[str, Any]]`
  - `list_documents() -> List[Dict[str, Any]]`
  - `delete_document(doc_id: str) -> bool`
  - `insert_chunks_batch(doc_id: str, chunks: List[Dict[str, Any]]) -> List[int]` (returns SQLite `rowid`s for HNSW labels and inserts into `chunks_fts`)
  - `get_chunks_by_rowids(rowids: List[int]) -> Dict[int, Dict[str, Any]]` (filters `is_deleted = 0`)
  - `search_bm25(query: str, document_ids: Optional[List[str]] = None, limit: int = 24) -> List[Dict[str, Any]]`
  - `insert_section_summaries(doc_id: str, summaries: List[Dict[str, Any]]) -> None`
  - `get_section_summaries(document_ids: Optional[List[str]] = None, limit: int = 12) -> List[Dict[str, Any]]`
  - `create_conversation(conversation_id: str, title: str, document_scope: str) -> None`
  - `list_conversations() -> List[Dict[str, Any]]`
  - `get_conversation(conversation_id: str) -> Optional[Dict[str, Any]]`
  - `delete_conversation(conversation_id: str) -> bool`
  - `add_message(conversation_id: str, role: str, content: str, sources: Optional[List[Dict[str, Any]]] = None) -> int`
  - `get_messages(conversation_id: str, limit: int = 20) -> List[Dict[str, Any]]`
  - `get_cache_entries(scope_key: str, min_created_at: float) -> List[Dict[str, Any]]`
  - `insert_cache_entry(scope_key: str, query_text: str, embedding_bytes: bytes, answer: str, sources: List[Dict[str, Any]]) -> None`
  - `invalidate_cache_for_document(doc_id: str) -> None`

- [ ] **Step 1: Write failing tests in `backend/tests/test_db_service.py`**
  - `test_document_and_chunk_lifecycle(tmp_path)`: create doc, insert chunk batch, fetch by rowid, verify `is_deleted=0`, delete doc, verify `get_chunks_by_rowids` excludes deleted chunks.
  - `test_bm25_search_and_special_chars(tmp_path)`: insert chunks with `"C++ API-key"` and `"FastAPI routing"`, query `search_bm25('C++ "API-key" OR NOT')`, assert no `OperationalError` and relevant chunk returned.
  - `test_conversations_and_messages_crud(tmp_path)`: create conversation, add user & assistant messages with sources, list conversations, get conversation with messages, delete conversation.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_db_service.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'app.services.db_service'`).
- [ ] **Step 3: Implement `DatabaseService` in `backend/app/services/db_service.py`**
  - Use thread-safe connections (`sqlite3.connect(self.db_path, check_same_thread=False)` with a `threading.RLock()` and `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`).
  - Sanitize FTS5 query tokens by extracting alphanumeric/word tokens (`re.findall(r"[A-Za-z0-9_]+", query)`) joined with `OR` so punctuation never triggers FTS5 syntax errors.
- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_db_service.py -v`
  - Expected: PASS (3 passed).
- [ ] **Step 5: Commit**
  - `git add backend/app/services/db_service.py backend/tests/test_db_service.py`
  - `git commit -m "feat: add SQLite persistence and FTS5 BM25 database service"`

---

### Task 3: Disk-Persisted HNSW Index, Hybrid Search & Reranking (`retrieval_service.py`)

**Files:**
- Modify: `backend/app/services/retrieval_service.py`
- Modify: `backend/tests/test_retrieval_service.py`

**Interfaces:**
- Consumes: `DatabaseService` (`insert_chunks_batch`, `get_chunks_by_rowids`, `search_bm25`, `create_document`, `update_document_status`, `get_document`, `delete_document`, `list_documents`), `settings.HNSW_DIR`, `settings.CANDIDATE_TOP_K`, `settings.RERANK_TOP_K`, `settings.ENABLE_RERANKER`, `settings.RERANKER_MODEL_NAME`
- Produces (`DocumentStore`):
  - `init_index() -> None` (loads or creates `hnswlib.Index(space="cosine", dim=384)` from `HNSW_DIR/index.bin`)
  - `add_document(document_id: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray, page_count: int, file_name: Optional[str] = None) -> None`
  - `add_chunks_batch(document_id: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None`
  - `delete_document(document_id: str) -> bool`
  - `document_count() -> int`
  - `search(document_id: Optional[str], query_vector: np.ndarray, query_text: str = "", top_k: int = settings.DEFAULT_TOP_K, threshold: float = settings.RELEVANCE_THRESHOLD, document_ids: Optional[List[str]] = None, use_reranker: bool = True) -> List[Dict[str, Any]]`
  - `rerank_chunks(query_text: str, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]`

- [ ] **Step 1: Write failing tests in `backend/tests/test_retrieval_service.py`**
  - `test_hnsw_persistence_across_reload(tmp_path)`: add a document to `DocumentStore`, instantiate a new `DocumentStore` pointing to the same `tmp_path`, verify `search` still finds the chunk.
  - `test_empty_index_returns_empty(tmp_path)`: search on a fresh `DocumentStore` returns `[]` without error.
  - `test_hybrid_search_and_multi_doc_scope(tmp_path)`: index two docs, verify `document_ids=[doc1]` filters to `doc1`, `document_ids=None` searches both, and BM25 boosts exact keyword matches via RRF.
  - `test_reranker_called_and_fallback(tmp_path)`: mock `CrossEncoder.predict` to reorder candidates; also verify fallback to RRF order when `use_reranker=False` or loader raises.
  - `test_deleted_document_excluded_from_search(tmp_path)`: delete `doc1`, verify `search` returns `[]` for `doc1`.
- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_retrieval_service.py -v`
  - Expected: FAIL on new persistence/hybrid/rerank assertions.
- [ ] **Step 3: Implement HNSW + Hybrid RRF + CrossEncoder in `backend/app/services/retrieval_service.py`**
  - Dynamically resize `hnswlib` `max_elements` (`resize_index(current * 2)`) when capacity is approached, and persist `save_index()` after batches/documents.
  - Keep `RELEVANCE_THRESHOLD` gatekeeping on the dense cosine score (for non-overview queries where `threshold > 0`) so out-of-scope queries still return `[]`.
  - Include `document_id` and `file_name` in each returned result dict alongside `page`, `snippet`, `score`, `chunk_id`.
- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_retrieval_service.py -v`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add backend/app/services/retrieval_service.py backend/tests/test_retrieval_service.py`
  - `git commit -m "feat: add disk-persisted HNSW index, hybrid RRF search, and cross-encoder reranking"`

---

### Task 4: Open-Source Local OCR Fallback & Streaming Page Batches (`pdf_service.py`)

**Files:**
- Modify: `backend/app/services/pdf_service.py`
- Modify: `backend/tests/test_pdf_service.py`

**Interfaces:**
- Produces (`pdf_service.py`):
  - `extract_pages_from_pdf_bytes(pdf_bytes: bytes) -> List[Dict[str, Any]]` (uses OCR fallback on 0-word pages)
  - `iter_pdf_page_batches(pdf_path: str, batch_size: int = 25) -> Iterator[Tuple[int, List[Dict[str, Any]]]]` (yields `(total_pages, batch_pages)` without holding all pages in memory)

- [ ] **Step 1: Write failing tests in `backend/tests/test_pdf_service.py`**
  - `test_scanned_pdf_uses_ocr_fallback(monkeypatch)`: create an image-only PDF (draw text onto a pixmap or blank page with 0 selectable text), mock `_run_ocr_on_page` to return `"Scanned invoice total $420"`, verify `extract_pages_from_pdf_bytes` returns `[{"page_number": 1, "text": "Scanned invoice total $420"}]`.
  - `test_scanned_pdf_empty_ocr_raises(monkeypatch)`: mock `_run_ocr_on_page` to return `""`, verify `PDFExtractionError` is raised.
  - `test_iter_pdf_page_batches(tmp_path)`: create a 5-page PDF, iterate with `batch_size=2`, verify 3 batches (`2, 2, 1` pages) and `total_pages == 5`.
- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_pdf_service.py -v`
  - Expected: FAIL (`Scanned or image-only PDF` / `iter_pdf_page_batches` not defined).
- [ ] **Step 3: Implement lazy `RapidOCR` fallback and `iter_pdf_page_batches` in `backend/app/services/pdf_service.py`**
  - Lazy-load `RapidOCR()` in a module-level singleton `_ocr_engine` only when a page has 0 selectable words.
  - Render page at `dpi=200` (`pix = page.get_pixmap(dpi=200)`), pass PNG bytes (`pix.tobytes("png")`) to `RapidOCR`, join detected text lines.
- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_pdf_service.py -v`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add backend/app/services/pdf_service.py backend/tests/test_pdf_service.py`
  - `git commit -m "feat: add local RapidOCR fallback and streaming page batch iterator"`

---

### Task 5: Extractive Hierarchical Summarization & Async Ingestion Worker (`ingestion_service.py`)

**Files:**
- Create: `backend/app/services/ingestion_service.py`
- Test: `backend/tests/test_ingestion_service.py`

**Interfaces:**
- Consumes: `iter_pdf_page_batches`, `chunk_pages`, `embedding_service.encode_texts`, `document_store.add_chunks_batch`, `db_service.update_document_status`, `db_service.insert_section_summaries`, `settings.SECTION_SUMMARY_WINDOW`
- Produces:
  - `build_section_summary(pages: List[Dict[str, Any]]) -> Dict[str, Any]` (`{"start_page": int, "end_page": int, "summary_text": str}`)
  - `IngestionService.enqueue_document(doc_id: str, pdf_path: str) -> None`
  - `IngestionService.ingest_document_sync(doc_id: str, pdf_path: str) -> Dict[str, Any]`

- [ ] **Step 1: Write failing tests in `backend/tests/test_ingestion_service.py`**
  - `test_build_section_summary_extractive()`: pass 5 pages of text, verify `start_page=1`, `end_page=5`, non-empty `summary_text` bounded in length without calling Gemini.
  - `test_ingest_document_updates_progress_and_summaries(tmp_path)`: create a multi-page PDF on disk, run `ingest_document_sync`, verify SQLite doc `status == "completed"`, `processed_pages == page_count`, `chunk_count > 0`, and `section_summaries` populated.
  - `test_ingest_corrupted_pdf_marks_failed(tmp_path)`: pass invalid PDF bytes, run `ingest_document_sync`, verify `status == "failed"` and `error_message` is populated.
- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_ingestion_service.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `ingestion_service.py`**
  - Use `ThreadPoolExecutor(max_workers=2)` for `enqueue_document`.
  - Stream batches of 25 pages, chunk each batch, encode embeddings in sub-batches of 64, write via `document_store.add_chunks_batch`, build extractive summary per `SECTION_SUMMARY_WINDOW` pages, and update `processed_pages` in SQLite.
- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_ingestion_service.py -v`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add backend/app/services/ingestion_service.py backend/tests/test_ingestion_service.py`
  - `git commit -m "feat: add async batched ingestion worker and local extractive section summaries"`

---

### Task 6: Semantic Cache, Query Rewriting & SSE Streaming (`cache_service.py`, `llm_service.py`)

**Files:**
- Create: `backend/app/services/cache_service.py`
- Modify: `backend/app/services/llm_service.py`
- Test: `backend/tests/test_cache_and_llm.py`

**Interfaces:**
- Produces (`cache_service.py`):
  - `SemanticCacheService.get_cached_answer(scope_key: str, query_vector: np.ndarray) -> Optional[Dict[str, Any]]`
  - `SemanticCacheService.set_cached_answer(scope_key: str, query_text: str, query_vector: np.ndarray, answer: str, sources: List[Dict[str, Any]]) -> None`
  - `SemanticCacheService.make_scope_key(document_ids: Optional[List[str]]) -> str`
- Produces (`llm_service.py`):
  - `LLMService.rewrite_query(question: str, history: List[Dict[str, Any]]) -> str`
  - `LLMService.stream_answer(question: str, context_chunks: List[Dict[str, Any]], history: Optional[List[Dict[str, Any]]] = None, model_name: Optional[str] = None) -> Iterator[str]`

- [ ] **Step 1: Write failing tests in `backend/tests/test_cache_and_llm.py`**
  - `test_semantic_cache_hit_and_scope_isolation(tmp_path)`: store normalized vector for `scope="doc1"`, query with near-identical vector (`cos >= 0.95`) on `doc1` -> hit; query on `doc2` -> miss; query with orthogonal vector -> miss.
  - `test_rewrite_query_with_history(monkeypatch)`: mock `generate_content` to return `"What is the revenue of Acme Corp?"`, verify `rewrite_query("What is its revenue?", history)` returns rewritten query; when `history` is empty, returns original question without calling Gemini.
  - `test_stream_answer_yields_chunks(monkeypatch)`: mock `client.models.generate_content_stream` to yield 2 text chunks, verify `stream_answer` yields both strings in order.
- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_cache_and_llm.py -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement `cache_service.py` and extend `llm_service.py`**
  - In `rewrite_query`, pass last 4 turns (`user`/`assistant`) with a concise instruction to resolve pronouns into a standalone search query; on any error, fall back to original `question`.
  - In `stream_answer`, include recent conversation turns in the prompt (if provided) and stream via `client.models.generate_content_stream(...)`.
- [ ] **Step 4: Run tests to verify they pass**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_cache_and_llm.py -v`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add backend/app/services/cache_service.py backend/app/services/llm_service.py backend/tests/test_cache_and_llm.py`
  - `git commit -m "feat: add SQLite semantic cache, multi-turn query rewriting, and Gemini SSE streaming"`

---

### Task 7: FastAPI Endpoints for Multi-Doc, Async Upload, Conversations & SSE (`models.py`, `main.py`)

**Files:**
- Modify: `backend/app/models.py`
- Modify: `backend/app/main.py`
- Modify: `backend/tests/test_api_endpoints.py`

**Interfaces:**
- Consumes: `db_service`, `document_store`, `ingestion_service`, `semantic_cache`, `llm_service`, `embedding_service`
- Produces HTTP endpoints:
  - `POST /api/upload` (optional query param `async: bool = False`; sync `201` if `<= SYNC_UPLOAD_MAX_BYTES` and not `async`, else `202` with `status: "processing"`)
  - `GET /api/documents`, `GET /api/documents/{document_id}/status`, `GET /api/documents/{document_id}/file`, `DELETE /api/documents/{document_id}`
  - `GET /api/conversations`, `GET /api/conversations/{conversation_id}`, `DELETE /api/conversations/{conversation_id}`
  - `POST /api/ask` (supports `document_id` or `document_ids`, `conversation_id`, returns `answer`, `sources`, `conversation_id`, `cached`)
  - `POST /api/ask/stream` (SSE `meta`, `token`, `done`, `error` events)

- [ ] **Step 1: Write failing tests in `backend/tests/test_api_endpoints.py`**
  - `test_documents_list_file_and_delete(client)`: upload PDF, `GET /api/documents` lists it, `GET /api/documents/{id}/file` returns `200` `application/pdf`, `DELETE /api/documents/{id}` returns `200` and removes it.
  - `test_async_upload_and_409_while_processing(client)`: `POST /api/upload?async=true` returns `202` with `status="processing"`; if status is `"processing"`, `POST /api/ask` returns `409 Conflict`; `GET /api/documents/{id}/status` returns status payload.
  - `test_ask_stream_and_conversation_persistence(client, monkeypatch)`: mock `llm_service.stream_answer`, call `POST /api/ask/stream`, parse SSE `meta`/`token`/`done` events, then `GET /api/conversations` and `GET /api/conversations/{id}` verify persisted messages.
- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests/test_api_endpoints.py -v`
  - Expected: FAIL on new endpoints/fields.
- [ ] **Step 3: Update `backend/app/models.py` and `backend/app/main.py`**
  - Initialize `db_service.init_db()` and `document_store.init_index()` in `lifespan`.
  - Wire overview queries (`_is_overview_query`) to include `db_service.get_section_summaries(document_ids)`.
  - Save uploaded PDFs to `settings.PDF_DIR / f"{doc_id}.pdf"` for both sync and async paths so the inline viewer always has the file.
- [ ] **Step 4: Run full backend test suite**
  - Run: `.\venv\Scripts\python.exe -m pytest backend/tests -v`
  - Expected: All backend tests PASS.
- [ ] **Step 5: Commit**
  - `git add backend/app/models.py backend/app/main.py backend/tests/test_api_endpoints.py`
  - `git commit -m "feat: add multi-doc, async upload, conversation CRUD, and SSE streaming endpoints"`

---

### Task 8: Frontend API Client & ChatGPT/Claude-Style Sidebar (`api.js`, `Sidebar.jsx`)

**Files:**
- Modify: `frontend/src/api.js`
- Create: `frontend/src/components/Sidebar.jsx`

**Interfaces:**
- Produces (`frontend/src/api.js`):
  - `uploadPdfAsync(file)` -> `POST /api/upload?async=true`
  - `listDocuments()`, `getDocumentStatus(id)`, `deleteDocument(id)`, `getDocumentFileUrl(id)`
  - `listConversations()`, `getConversation(id)`, `deleteConversation(id)`
  - `askQuestionStream({ documentId, documentIds, question, conversationId, topK, onMeta, onToken, onDone, onError })`
- Produces (`Sidebar.jsx`):
  - Props: `conversations`, `activeConversationId`, `onNewChat`, `onSelectConversation`, `onDeleteConversation`, `documents`, `selectedScope` (`"all"` or `document_id`), `onSelectScope`, `onDeleteDocument`, `onUploadFile`, `isUploading`.

- [ ] **Step 1: Update `frontend/src/api.js` with new endpoints and SSE `ReadableStream` parser**
- [ ] **Step 2: Create `frontend/src/components/Sidebar.jsx`**
  - Top **+ New Chat** button, scrollable **Conversations** list (title, delete icon), and **Document Library** section (upload button, **All Documents** toggle, per-document item with page/chunk count or live ingestion progress bar `processed_pages / page_count`, delete button).
- [ ] **Step 3: Verify frontend build & lint**
  - Run in `frontend/`: `npm run lint` and `npm run build`
  - Expected: Exit code 0.
- [ ] **Step 4: Commit**
  - `git add frontend/src/api.js frontend/src/components/Sidebar.jsx`
  - `git commit -m "feat: add SSE streaming client and ChatGPT-style sidebar with document library"`

---

### Task 9: Side-by-Side Inline PDF Viewer, Streaming Chat & 3-Pane Layout (`PdfViewer.jsx`, `ChatSection.jsx`, `App.jsx`, `index.css`)

**Files:**
- Create: `frontend/src/components/PdfViewer.jsx`
- Modify: `frontend/src/components/ChatSection.jsx`
- Modify: `frontend/src/App.jsx`
- Modify: `frontend/src/index.css`

**Interfaces:**
- Consumes: `getDocumentFileUrl`, `askQuestionStream`, `Sidebar`
- Produces (`PdfViewer.jsx`):
  - Props: `documentId`, `fileName`, `targetPage`, `highlightText`, `onClose`
  - Uses `pdfjs-dist` (`GlobalWorkerOptions.workerSrc` bundled via `new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).toString()`) to render the PDF page canvas + text layer, jump to `targetPage`, and highlight matching words from `highlightText`.

- [ ] **Step 1: Create `frontend/src/components/PdfViewer.jsx`**
  - Render page navigation (`Prev` / `Next` / `Page X of Y`), canvas + text layer, and automatic highlight of `highlightText` tokens on `targetPage`.
- [ ] **Step 2: Update `frontend/src/components/ChatSection.jsx`**
  - Support `conversationId`, `selectedScope` (single doc or `"all"`), live SSE token streaming into the active assistant message, and clickable `Page X` citation pills (`onCitationClick(source)` which opens/jumps `PdfViewer` to `source.document_id` and `source.page` with `source.snippet`).
- [ ] **Step 3: Update `frontend/src/App.jsx` and `frontend/src/index.css`**
  - Integrate `Sidebar` + `ChatSection` + side-by-side `PdfViewer` in a clean responsive 3-pane layout, including ingestion status polling (`setInterval` while any document is `queued`/`processing`).
- [ ] **Step 4: Verify frontend lint, production build, and full backend test suite**
  - Run in `frontend/`: `npm run lint` and `npm run build`
  - Run in root: `.\venv\Scripts\python.exe -m pytest backend/tests -v`
  - Expected: Both pass with 0 errors.
- [ ] **Step 5: Commit**
  - `git add frontend/src/components/PdfViewer.jsx frontend/src/components/ChatSection.jsx frontend/src/App.jsx frontend/src/index.css`
  - `git commit -m "feat: add side-by-side PDF viewer with citation jump/highlight and 3-pane streaming UI"`
