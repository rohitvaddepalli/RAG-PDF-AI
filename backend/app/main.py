"""FastAPI application entrypoint for RAG PDF AI."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
from typing import Any, AsyncGenerator, Dict, Iterator, List, Optional
import uuid

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models import (
    AskRequest,
    AskResponse,
    ConversationDetail,
    ConversationSummary,
    DocumentInfo,
    DocumentStatusResponse,
    HealthResponse,
    SourceReference,
    UploadResponse,
)
from app.services.cache_service import semantic_cache
from app.services.chunking_service import chunk_pages
from app.services.db_service import db_service
from app.services.embedding_service import embedding_service
from app.services.ingestion_service import build_section_summary, ingestion_service
from app.services.llm_service import llm_service
from app.services.pdf_service import PDFExtractionError, extract_pages_from_pdf_bytes
from app.services.retrieval_service import document_store

_FALLBACK_NOT_FOUND = "I couldn't find this in the document"

_OVERVIEW_QUERY_RE = re.compile(
    r"\b(summar(y|ize|ise)|overview|takeaways?|main\s+points?|key\s+points?|"
    r"action\s+items?|recommendations?|primary\s+findings?|"
    r"what\s+is\s+(this|the)\s+(pdf|doc(ument)?|file)\s+about)\b",
    re.IGNORECASE,
)


def _is_overview_query(question: str) -> bool:
    """Return True for broad document-overview or summary questions."""
    return bool(_OVERVIEW_QUERY_RE.search(question))


def _sse_event(event: str, data: Dict[str, Any]) -> str:
    """Format a Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _persist_sync_section_summaries(doc_id: str, pages: List[Dict[str, Any]]) -> None:
    """Generate and persist extractive section summaries for synchronously uploaded PDFs."""
    window_size = max(1, int(settings.SECTION_SUMMARY_WINDOW))
    summaries: List[Dict[str, Any]] = []
    for section_idx, start in enumerate(range(0, len(pages), window_size)):
        window_pages = pages[start : start + window_size]
        summary = build_section_summary(window_pages)
        if summary["summary_text"]:
            summaries.append(
                {
                    "section_index": section_idx,
                    "start_page": summary["start_page"],
                    "end_page": summary["end_page"],
                    "title": f"Pages {summary['start_page']}-{summary['end_page']}",
                    "summary": summary["summary_text"],
                }
            )
    if summaries:
        db_service.insert_section_summaries(doc_id, summaries)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager to initialize DB, index, and embedding model."""
    db_service.init_db()
    document_store.init_index()
    print("Initializing embedding model...")
    embedding_service.load_model()
    print("Embedding model loaded successfully.")
    yield
    ingestion_service.shutdown()
    print("Shutting down RAG PDF AI backend.")


app = FastAPI(
    title="RAG PDF AI Backend",
    description="Production-grade API for querying PDFs via local embeddings and Google Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["Monitoring"])
async def health_check() -> HealthResponse:
    """Return system health status and indexed document metrics."""
    return HealthResponse(
        status="healthy",
        embedding_model_loaded=embedding_service.is_loaded,
        documents_in_memory=document_store.document_count(),
    )


def _process_upload_sync(filename: str, pdf_bytes: bytes, async_mode: bool):
    """Persist uploaded PDF bytes and run either synchronous or queued async ingestion."""
    doc_id = uuid.uuid4().hex
    pdf_dir = Path(settings.PDF_DIR)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"{doc_id}.pdf"
    pdf_path.write_bytes(pdf_bytes)

    if not async_mode and len(pdf_bytes) <= settings.SYNC_UPLOAD_MAX_BYTES:
        try:
            pages = extract_pages_from_pdf_bytes(pdf_bytes)
        except PDFExtractionError as e:
            pdf_path.unlink(missing_ok=True)
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        except Exception as e:
            pdf_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An unexpected error occurred while parsing the PDF: {str(e)}",
            )

        chunks = chunk_pages(
            pages=pages,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        if not chunks:
            pdf_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid text chunks could be extracted from this document.",
            )

        try:
            chunk_texts = [c["text"] for c in chunks]
            embeddings_matrix = embedding_service.encode_texts(chunk_texts)
        except Exception as e:
            pdf_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to compute embeddings: {str(e)}",
            )

        document_store.add_document(
            document_id=doc_id,
            chunks=chunks,
            embeddings=embeddings_matrix,
            page_count=len(pages),
            file_name=filename,
        )
        db_service.update_document_status(
            doc_id=doc_id,
            status="completed",
            processed_pages=len(pages),
            page_count=len(pages),
            chunk_count=len(chunks),
        )
        _persist_sync_section_summaries(doc_id, pages)

        return UploadResponse(
            document_id=doc_id,
            page_count=len(pages),
            chunk_count=len(chunks),
            file_name=filename,
            status="completed",
        )

    db_service.create_document(doc_id, filename, status="processing")
    ingestion_service.enqueue_document(doc_id, str(pdf_path))
    accepted_payload = UploadResponse(
        document_id=doc_id,
        page_count=0,
        chunk_count=0,
        file_name=filename,
        status="processing",
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=accepted_payload.model_dump(),
    )


@app.post(
    "/api/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["RAG Operations"],
)
async def upload_pdf(
    file: UploadFile = File(...),
    async_mode: bool = Query(False, alias="async"),
):
    """
    Upload a PDF document. Small synchronous uploads are indexed immediately (201);
    large or `async=true` uploads are queued in the background worker (202).
    """
    filename = file.filename or "uploaded.pdf"
    content_type = file.content_type or ""
    if not filename.lower().endswith(".pdf") and content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only PDF files (.pdf) are supported.",
        )

    try:
        pdf_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(pdf_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded PDF file is empty (0 bytes).",
        )

    if len(pdf_bytes) > settings.MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size exceeds the maximum allowed limit of "
                f"{settings.MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
            ),
        )

    return await run_in_threadpool(_process_upload_sync, filename, pdf_bytes, async_mode)


@app.get("/api/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_documents() -> List[DocumentInfo]:
    """List all uploaded documents ordered newest first."""
    return [DocumentInfo(**doc) for doc in db_service.list_documents()]


@app.get(
    "/api/documents/{document_id}/status",
    response_model=DocumentStatusResponse,
    tags=["Documents"],
)
async def get_document_status(document_id: str) -> DocumentStatusResponse:
    """Return ingestion status and progress metrics for a single document."""
    doc = db_service.get_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return DocumentStatusResponse(**doc)


@app.get("/api/documents/{document_id}/file", tags=["Documents"])
async def get_document_file(document_id: str) -> FileResponse:
    """Stream the original uploaded PDF file from disk."""
    doc = db_service.get_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    pdf_path = Path(settings.PDF_DIR) / f"{document_id}.pdf"
    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF file for document '{document_id}' not found on disk.",
        )
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=doc["file_name"],
    )


@app.delete("/api/documents/{document_id}", tags=["Documents"])
def delete_document(document_id: str) -> Dict[str, Any]:
    """Delete a document, cancelling any active ingestion, its chunks, and its PDF file."""
    doc = db_service.get_document(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    finished = ingestion_service.cancel_document(document_id, timeout=2.0)
    if not finished:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{document_id}' is currently cancelling active ingestion. Please retry shortly.",
        )

    document_store.delete_document(document_id)
    pdf_path = Path(settings.PDF_DIR) / f"{document_id}.pdf"
    pdf_path.unlink(missing_ok=True)
    return {"deleted": True, "document_id": document_id}


@app.get("/api/conversations", response_model=List[ConversationSummary], tags=["Conversations"])
async def list_conversations() -> List[ConversationSummary]:
    """List all persisted conversations ordered by most recently updated."""
    return [ConversationSummary(**conv) for conv in db_service.list_conversations()]


@app.get(
    "/api/conversations/{conversation_id}",
    response_model=ConversationDetail,
    tags=["Conversations"],
)
async def get_conversation(conversation_id: str) -> ConversationDetail:
    """Retrieve a conversation and its persisted message history."""
    conv = db_service.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return ConversationDetail(**conv)


@app.delete("/api/conversations/{conversation_id}", tags=["Conversations"])
async def delete_conversation(conversation_id: str) -> Dict[str, Any]:
    """Delete a conversation and all its messages."""
    if not db_service.delete_conversation(conversation_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return {"deleted": True, "conversation_id": conversation_id}


def _resolve_target_document_ids(payload: AskRequest) -> List[str]:
    """Validate and resolve target document IDs for a query, enforcing 404/409/400 status rules."""
    requested: List[str] = []
    if payload.document_ids:
        requested.extend(payload.document_ids)
    if payload.document_id and payload.document_id not in requested:
        requested.append(payload.document_id)

    if requested:
        unique_ids = list(dict.fromkeys(requested))
        for doc_id in unique_ids:
            doc = db_service.get_document(doc_id)
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document '{doc_id}' not found.",
                )
            if doc["status"] in ("queued", "processing"):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Document '{doc_id}' is still {doc['status']}. Please wait for ingestion to complete.",
                )
            if doc["status"] == "failed":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Document '{doc_id}' failed ingestion: {doc.get('error_message') or 'unknown error'}",
                )
        return unique_ids

    completed_docs = [
        d for d in db_service.list_documents() if d["status"] in ("completed", "ready")
    ]
    if not completed_docs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No completed documents found. Please upload a PDF first.",
        )
    return [d["document_id"] for d in completed_docs]


def _serialize_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize retrieved chunks into serializable SourceReference payloads."""
    return [
        {
            "page": int(c["page"]),
            "snippet": c["snippet"],
            "score": float(c["score"]),
            "document_id": c.get("document_id"),
            "file_name": c.get("file_name"),
        }
        for c in chunks
    ]


def _persist_turn(
    conversation_id: str,
    question: str,
    answer: str,
    sources: List[Dict[str, Any]],
) -> None:
    """Persist a user question and assistant answer pair in SQLite."""
    db_service.add_message(conversation_id, "user", question)
    db_service.add_message(conversation_id, "assistant", answer, sources=sources)


def _prepare_ask_context(payload: AskRequest) -> Dict[str, Any]:
    """Resolve documents, conversation history, semantic cache, and retrieved chunks."""
    cleaned_question = payload.question.strip()
    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace only.",
        )

    target_ids = _resolve_target_document_ids(payload)
    scope_key = semantic_cache.make_scope_key(target_ids)

    if payload.conversation_id:
        conversation_id = payload.conversation_id
        if db_service.get_conversation(conversation_id) is None:
            db_service.create_conversation(
                conversation_id=conversation_id,
                title=cleaned_question[:60],
                document_scope=scope_key,
            )
            history: List[Dict[str, Any]] = []
        else:
            history = db_service.get_messages(conversation_id, limit=10)
    else:
        conversation_id = uuid.uuid4().hex
        db_service.create_conversation(
            conversation_id=conversation_id,
            title=cleaned_question[:60],
            document_scope=scope_key,
        )
        history = []

    search_query = (
        llm_service.rewrite_query(cleaned_question, history) if history else cleaned_question
    )

    try:
        query_vector = embedding_service.encode_query(search_query)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to encode question into embedding vector: {str(e)}",
        )

    cached_hit = semantic_cache.get_cached_answer(scope_key, query_vector)
    if cached_hit is not None:
        cached_sources = cached_hit.get("sources") or []
        _persist_turn(conversation_id, cleaned_question, cached_hit["answer"], cached_sources)
        return {
            "conversation_id": conversation_id,
            "cleaned_question": cleaned_question,
            "search_query": search_query,
            "query_vector": query_vector,
            "scope_key": scope_key,
            "history": history,
            "cached": True,
            "fallback": False,
            "answer": cached_hit["answer"],
            "sources": cached_sources,
            "chunks": [],
        }

    top_k = payload.top_k or settings.DEFAULT_TOP_K
    is_overview = _is_overview_query(cleaned_question)
    threshold = -1.0 if is_overview else settings.RELEVANCE_THRESHOLD

    try:
        retrieved_chunks = document_store.search(
            document_id=None,
            query_vector=query_vector,
            query_text=search_query,
            top_k=top_k,
            threshold=threshold,
            document_ids=target_ids,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {str(e)}",
        )

    if is_overview:
        summary_cap = max(top_k, 4)
        combined_cap = max(top_k, 6)
        summaries = db_service.get_section_summaries(
            document_ids=target_ids, limit=summary_cap
        )
        summary_chunks = [
            {
                "page": int(s["start_page"]),
                "snippet": s["summary"],
                "score": 1.0,
                "document_id": s["document_id"],
                "file_name": s["file_name"],
            }
            for s in summaries
            if s.get("summary")
        ][:summary_cap]
        if summary_chunks:
            retrieved_chunks = (summary_chunks + retrieved_chunks)[:combined_cap]

    if not retrieved_chunks:
        _persist_turn(conversation_id, cleaned_question, _FALLBACK_NOT_FOUND, [])
        return {
            "conversation_id": conversation_id,
            "cleaned_question": cleaned_question,
            "search_query": search_query,
            "query_vector": query_vector,
            "scope_key": scope_key,
            "history": history,
            "cached": False,
            "fallback": True,
            "answer": _FALLBACK_NOT_FOUND,
            "sources": [],
            "chunks": [],
        }

    return {
        "conversation_id": conversation_id,
        "cleaned_question": cleaned_question,
        "search_query": search_query,
        "query_vector": query_vector,
        "scope_key": scope_key,
        "history": history,
        "cached": False,
        "fallback": False,
        "answer": None,
        "sources": _serialize_sources(retrieved_chunks),
        "chunks": retrieved_chunks,
    }


@app.post("/api/ask", response_model=AskResponse, tags=["RAG Operations"])
def ask_question(payload: AskRequest) -> AskResponse:
    """Search document chunks, check semantic cache, and return a grounded answer."""
    ctx = _prepare_ask_context(payload)
    if ctx["cached"] or ctx["fallback"]:
        return AskResponse(
            answer=ctx["answer"],
            sources=[SourceReference(**s) for s in ctx["sources"]],
            conversation_id=ctx["conversation_id"],
            cached=ctx["cached"],
        )

    try:
        answer_text = llm_service.generate_answer(
            question=ctx["cleaned_question"],
            context_chunks=ctx["chunks"],
            history=ctx["history"] or None,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM synthesis failed: {str(e)}",
        )

    _persist_turn(ctx["conversation_id"], ctx["cleaned_question"], answer_text, ctx["sources"])
    semantic_cache.set_cached_answer(
        scope_key=ctx["scope_key"],
        query_text=ctx["search_query"],
        query_vector=ctx["query_vector"],
        answer=answer_text,
        sources=ctx["sources"],
    )

    return AskResponse(
        answer=answer_text,
        sources=[SourceReference(**s) for s in ctx["sources"]],
        conversation_id=ctx["conversation_id"],
        cached=False,
    )


@app.post("/api/ask/stream", tags=["RAG Operations"])
async def ask_question_stream(payload: AskRequest) -> StreamingResponse:
    """Stream grounded answer tokens over Server-Sent Events (SSE)."""
    ctx = await run_in_threadpool(_prepare_ask_context, payload)
    conversation_id = ctx["conversation_id"]
    sources = ctx["sources"]

    def event_generator() -> Iterator[str]:
        yield _sse_event(
            "meta",
            {
                "conversation_id": conversation_id,
                "sources": sources,
                "cached": ctx["cached"],
            },
        )

        if ctx["cached"] or ctx["fallback"]:
            answer_text = ctx["answer"]
            if answer_text:
                yield _sse_event("token", {"text": answer_text})
            yield _sse_event(
                "done",
                {
                    "answer": answer_text,
                    "sources": sources,
                    "conversation_id": conversation_id,
                    "cached": ctx["cached"],
                },
            )
            return

        answer_parts: List[str] = []
        try:
            for chunk_text in llm_service.stream_answer(
                question=ctx["cleaned_question"],
                context_chunks=ctx["chunks"],
                history=ctx["history"] or None,
            ):
                if chunk_text:
                    answer_parts.append(chunk_text)
                    yield _sse_event("token", {"text": chunk_text})

            full_answer = "".join(answer_parts).strip() or _FALLBACK_NOT_FOUND
            _persist_turn(conversation_id, ctx["cleaned_question"], full_answer, sources)
            semantic_cache.set_cached_answer(
                scope_key=ctx["scope_key"],
                query_text=ctx["search_query"],
                query_vector=ctx["query_vector"],
                answer=full_answer,
                sources=sources,
            )
            yield _sse_event(
                "done",
                {
                    "answer": full_answer,
                    "sources": sources,
                    "conversation_id": conversation_id,
                    "cached": False,
                },
            )
        except Exception as exc:
            yield _sse_event("error", {"detail": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
