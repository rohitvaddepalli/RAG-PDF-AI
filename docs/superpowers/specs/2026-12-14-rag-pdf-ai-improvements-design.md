# Design Spec: RAG PDF AI — Self-Contained Local Scaling & Feature Roadmap

**Date:** 2026-12-14  
**Status:** Ready for Approval (builder check completed)

---

## 1. Intent & Why

Upgrade **RAG PDF AI** from a single-PDF, in-memory prototype into a persistent, multi-document, high-scale Q&A application while keeping the entire stack **100% self-contained on the local machine** (no Docker, no external Postgres/Qdrant/Redis servers, no Celery brokers, and no paid vision APIs).

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Persistent Multi-Document Library:** Persist documents, PDFs, chunks, embeddings, and HNSW indexes across server restarts; allow users to manage multiple PDFs and query one or all documents.
2. **Multi-Turn Conversational Memory & Streaming:** Support follow-up questions that resolve prior context and stream Gemini responses via Server-Sent Events (SSE).
3. **Open-Source Scanned PDF OCR:** Automatically OCR image-only/scanned pages using a lightweight local open-source model so scanned PDFs are indexable without external binaries or paid APIs.
4. **Hybrid Search & Side-by-Side PDF Viewer:** Combine dense HNSW search with BM25 keyword search, and render the active PDF side-by-side in the UI with clickable `Page X` citation jump-and-highlight.
5. **10,000+ Page Scaling:** Support large PDFs via async background ingestion with progress polling, batched embedding writes, two-stage retrieval with cross-encoder reranking, and hierarchical section summaries for overview queries.
6. **Latency & Cost Control:** Add an embedded semantic query cache, preserve `RELEVANCE_THRESHOLD` gatekeeping, and keep LLM context tight (top 4–6 reranked chunks on `gemini-2.5-flash` at `temperature=0.0`).

### Non-Goals
- Multi-user authentication, tenant isolation, or cloud object storage.
- Distributed multi-node worker clusters (all background work runs in-process via a bounded thread pool).

### Anti-Goals
- Requiring Docker, external databases, Redis, or manual system binary installs (like Tesseract) on Windows.
- Breaking existing groundedness guarantees (refusing out-of-scope questions without calling Gemini when below threshold).

## 3. Constraints
- **OS & Runtime:** Windows, Python `venv` (FastAPI + Uvicorn + PyMuPDF + SentenceTransformers + `google-genai`), React 19 + Vite frontend.
- **Storage:** All persistent data lives under `backend/data/` (gitignored): SQLite database (`rag.db`), disk-persisted HNSW index (`hnsw/`), and uploaded PDFs (`pdfs/`).
- **Zero Paid Vision APIs:** OCR must run locally using lightweight open-source models.
- **Backward Compatibility:** Existing `/api/health`, `/api/upload`, `/api/ask` behaviors and grounded refusal semantics remain intact or cleanly extended.

## 4. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **A. Embedded HNSW (`hnswlib`) + SQLite (FTS5, Metadata, Cache, Jobs) + RapidOCR (Selected)** | Uses `hnswlib` for fast disk-persisted HNSW vector search, `sqlite3` (stdlib) for metadata, FTS5 BM25 search, chat history, ingestion jobs, and semantic cache, plus `rapidocr-onnxruntime` for local OCR. | Adds a few lightweight Python/npm packages (`hnswlib`, `rapidocr-onnxruntime`, `pdfjs-dist`), but achieves true HNSW + BM25 scaling for 10,000+ pages with zero external services. |
| **B. Pure SQLite + NumPy** | Stores embeddings as SQLite blobs and performs linear NumPy cosine scans. | Fewer dependencies, but linear scan degrades noticeably at 30,000–40,000+ chunks (10,000+ pages). |

**Decision:** Approach A, using `rapidocr-onnxruntime` instead of Gemini Vision per user requirement.

---

## 5. Architecture & Component Design

### 5.1 Persistent Storage & Multi-Document Library
- **Data Directory (`backend/data/`):**
  - `rag.db` (SQLite with WAL mode enabled for concurrent reads/writes).
  - `pdfs/{document_id}.pdf` (raw uploaded PDFs, served for the inline viewer).
  - `hnsw/index.bin` + `hnsw/id_map.json` (or SQLite-backed integer label mapping `chunk_rowid <-> chunk_id`).
- **SQLite Schema:**
  - `documents`: `id`, `file_name`, `page_count`, `chunk_count`, `status` (`queued|processing|completed|failed`), `processed_pages`, `error_message`, `created_at`.
  - `chunks`: `rowid` (used as `hnswlib` label), `chunk_id`, `document_id`, `page`, `text`, `is_deleted` (allows instant logical delete without rebuilding HNSW immediately; compaction can rebuild on startup/threshold).
  - `chunks_fts` (SQLite `FTS5` virtual table synced with `chunks` for BM25 keyword search).
  - `section_summaries`: `id`, `document_id`, `start_page`, `end_page`, `summary_text`.
  - `conversations`: `id`, `title`, `document_scope`, `created_at`, `updated_at`.
  - `messages`: `id`, `conversation_id`, `role`, `content`, `sources_json`, `created_at`.
  - `semantic_cache`: `id`, `scope_key`, `query_text`, `embedding_blob`, `answer`, `sources_json`, `created_at`.
- **API Endpoints:**
  - `GET /api/documents` — list all documents with status, page/chunk counts, and creation time.
  - `GET /api/documents/{document_id}/status` — poll ingestion progress (`status`, `processed_pages`, `page_count`, `chunk_count`, `error_message`).
  - `GET /api/documents/{document_id}/file` — stream/serve the stored PDF (`application/pdf`) for the inline viewer.
  - `DELETE /api/documents/{document_id}` — mark chunks deleted in SQLite/FTS5, remove PDF file and summaries, invalidate related cache entries.
- **Frontend Library UI:**
  - Sidebar/drawer or top library panel in `App.jsx` listing persisted PDFs, their ingestion status, delete button, and a scope selector (**active single PDF** or **All Documents**).

### 5.2 Multi-Turn Conversational Memory, Thread History & SSE Streaming
- **Conversational Memory & Multi-Thread History (ChatGPT/Claude-style):**
  - `AskRequest` accepts optional `conversation_id` and `document_ids: Optional[List[str]]` (preserving `document_id` for single-doc backward compatibility, or `"all"`). If `conversation_id` is omitted, a new conversation is created and titled from the first question.
  - When `conversation_id` has prior turns in SQLite, a lightweight query-rewriting step (using the last 4–6 turns via Gemini Flash) resolves pronouns/references before embedding & hybrid search.
  - Both user question and assistant answer + sources are persisted to `messages`.
  - **Conversation CRUD API:**
    - `GET /api/conversations` — list saved conversations ordered by `updated_at DESC` (`id`, `title`, `document_scope`, `updated_at`).
    - `GET /api/conversations/{conversation_id}` — fetch full message history and sources for a thread.
    - `DELETE /api/conversations/{conversation_id}` — delete a conversation and its messages.
  - **Frontend Chat History Sidebar:** ChatGPT/Claude-style sidebar with **New Chat**, a list of past conversations (click to switch and restore messages + document scope), and delete action.
- **SSE Streaming (`POST /api/ask/stream`):**
  - Uses FastAPI `StreamingResponse` (`text/event-stream`).
  - Events:
    - `event: meta` → `{ conversation_id, sources, cached }`
    - `event: token` → `{ text }` (streamed from `client.models.generate_content_stream(...)`)
    - `event: done` → `{ answer, sources, conversation_id }`
    - `event: error` → `{ detail }`
  - Keep `POST /api/ask` working as a non-streaming JSON endpoint for API compatibility and tests.
  - Frontend `api.js` reads the `ReadableStream` SSE events and updates the active assistant message in real time.

### 5.3 Lightweight Open-Source OCR Fallback
- **Engine:** `rapidocr-onnxruntime` (CPU-only ONNX models, pure Python wheel, no Tesseract binary needed on Windows). Lazy-loaded on first scanned page so normal text-PDF startups stay fast.
- **Extraction Flow (`pdf_service.py`):**
  - Iterate pages via PyMuPDF (`fitz`).
  - If `page.get_text("text", sort=True).strip()` has text, use it directly.
  - If a page has 0 selectable words, render the page to a PNG/numpy image (`page.get_pixmap(dpi=200)`) and run `RapidOCR` to extract text.
  - Raise `PDFExtractionError` only if all pages have 0 words even after OCR.

### 5.4 Hybrid Search & Inline PDF Viewer
- **Hybrid Search (`retrieval_service.py`):**
  1. **Dense Search:** Query `hnswlib` index (cosine space) for top candidates, filtered to active `document_id`s.
  2. **BM25 Keyword Search:** Query SQLite `FTS5` (`bm25(chunks_fts)`) filtered by `document_id`s.
  3. **Fusion:** Combine dense and BM25 ranked lists using Reciprocal Rank Fusion (RRF: `1 / (k + rank)`), then apply `RELEVANCE_THRESHOLD` gatekeeping on the dense similarity score so out-of-scope queries still short-circuit cleanly.
- **Inline Side-by-Side PDF Viewer:**
  - Install `pdfjs-dist` in `frontend/package.json`.
  - Render a split-pane workspace when a document is active: Chat on one side, `PdfViewer` component on the other.
  - Clicking any `Page X` citation pill (in current or historical messages) switches the viewer to that document (if in All Documents mode), jumps to page `X`, and highlights matching snippet text on the rendered page canvas/text layer.

### 5.5 Scaling to Large Documents (10,000+ Pages)
- **Upload Limit & Async Ingestion *(Author Call)*:**
  - Increase `MAX_FILE_SIZE_BYTES` (configurable, e.g., 200 MB default).
  - `POST /api/upload` preserves backward compatibility: small PDFs (<= 5 MB) without `?async=true` process synchronously and return `201 Created` with full `page_count` and `chunk_count` so existing API clients/tests work unchanged. When `?async=true` is passed (used by the frontend) or file size > 5 MB, `POST /api/upload` saves the PDF to `backend/data/pdfs/`, inserts a `processing` record in SQLite, enqueues ingestion on a bounded `ThreadPoolExecutor` (`max_workers=2`), and returns `202 Accepted` (`status: "processing"`, `document_id`).
  - `/api/ask` and `/api/ask/stream` return `409 Conflict` if a targeted document is still `queued` or `processing`.
  - Worker streams pages in batches (e.g., 25 pages / 64 chunks per batch), computes embeddings in batches, and writes incrementally to SQLite, `FTS5`, and `hnswlib`, updating `processed_pages` after each batch.
- **Two-Stage Retrieval + Reranking:**
  - Stage 1: Hybrid HNSW + FTS5 RRF retrieves top `CANDIDATE_TOP_K` (20–30) chunks.
  - Stage 2: Optional/configurable `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`, lazy-loaded) scores the 20–30 candidates and passes only the top 4–6 (`DEFAULT_TOP_K`) to Gemini.
- **Hierarchical Summarization *(Author Call)*:**
  - During ingestion, build section-level summaries per 20-page window using **local extractive condensation** (selecting representative/lead sentences per chunk/page without calling Gemini, avoiding extra API costs, rate limits, and offline failures), stored in `section_summaries`.
  - When `_is_overview_query(question)` triggers, retrieve from `section_summaries` in addition to top chunks so broad summary questions cover the entire 10,000-page document.

### 5.6 Latency & API Cost Management
- **Embedded Semantic Cache (`cache_service.py`):**
  - Before calling Gemini, check `semantic_cache` in SQLite for the same `scope_key` (sorted `document_ids`).
  - Compute cosine similarity between current query embedding and cached embeddings within TTL (e.g., 24h); if max similarity >= `SEMANTIC_CACHE_THRESHOLD` (0.95), return the cached answer + sources immediately.
- **Threshold Gatekeeping & Token Budgeting:**
  - Keep `RELEVANCE_THRESHOLD` short-circuit before LLM calls (for non-overview queries).
  - Keep context capped at top 4–6 reranked chunks with `gemini-2.5-flash` at `temperature=0.0`.

---

## 6. What's Left to the Builder
- Exact SQLite table DDL, migration/initialization on FastAPI lifespan startup, and HNSW compaction threshold details.
- Exact CSS/layout styling for the split-pane PDF viewer and document library drawer.
- Unit and integration test suites (mocking `RapidOCR`, `CrossEncoder`, and `google-genai` streaming in `pytest` so CI/local tests run fast without network or large model downloads).
