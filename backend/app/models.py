"""Pydantic data models for API requests and responses."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response returned upon PDF upload (sync completion or async queue)."""

    document_id: str = Field(..., description="Unique identifier for the uploaded document")
    page_count: int = Field(..., description="Total number of pages processed")
    chunk_count: int = Field(..., description="Total number of semantic chunks generated")
    file_name: Optional[str] = Field(None, description="Original name of the uploaded PDF file")
    status: Literal["completed", "processing", "queued"] = Field(
        "completed",
        description="Document processing status",
    )


class DocumentInfo(BaseModel):
    """Persisted document metadata and ingestion progress."""

    document_id: str = Field(..., description="Unique identifier for the document")
    file_name: str = Field(..., description="Original uploaded PDF file name")
    page_count: int = Field(0, description="Total number of pages in the PDF")
    processed_pages: int = Field(0, description="Number of pages processed so far")
    chunk_count: int = Field(0, description="Total number of indexed chunks")
    status: str = Field(..., description="Current document status")
    error_message: Optional[str] = Field(None, description="Error details if ingestion failed")
    created_at: float = Field(..., description="Unix timestamp when the document was created")


class DocumentStatusResponse(DocumentInfo):
    """Status polling response for a document."""


class AskRequest(BaseModel):
    """Request payload for asking a question against one or more documents."""

    document_id: Optional[str] = Field(None, description="Single document ID to query")
    document_ids: Optional[List[str]] = Field(
        None,
        description="List of document IDs to query; if omitted, searches all completed documents",
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Optional conversation ID for multi-turn history persistence",
    )
    question: str = Field(..., min_length=1, description="Question text to answer from the PDF(s)")
    top_k: Optional[int] = Field(4, ge=1, le=20, description="Maximum number of context chunks to retrieve")


class SourceReference(BaseModel):
    """Source reference citation from the document."""

    page: int = Field(..., description="1-indexed page number of the source chunk")
    snippet: str = Field(..., description="Verbatim textual excerpt from the chunk")
    score: float = Field(..., description="Relevance score")
    document_id: Optional[str] = Field(None, description="ID of the source document")
    file_name: Optional[str] = Field(None, description="File name of the source document")


class AskResponse(BaseModel):
    """Response returned for a question asked against one or more documents."""

    answer: str = Field(..., description="Grounded answer synthesized by the LLM or fallback message")
    sources: List[SourceReference] = Field(default_factory=list, description="List of source citations used")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for this Q&A turn")
    cached: bool = Field(False, description="Whether the answer was served from semantic cache")


class ConversationSummary(BaseModel):
    """Summary metadata for a persisted conversation."""

    conversation_id: str = Field(..., description="Unique conversation identifier")
    title: str = Field(..., description="Conversation title")
    document_scope: str = Field(..., description="Document scope key for the conversation")
    created_at: float = Field(..., description="Unix timestamp when conversation was created")
    updated_at: float = Field(..., description="Unix timestamp when conversation was last updated")
    message_count: int = Field(0, description="Total number of messages in the conversation")


class ConversationMessage(BaseModel):
    """A single persisted message inside a conversation."""

    id: int = Field(..., description="Unique message row ID")
    conversation_id: str = Field(..., description="Parent conversation ID")
    role: str = Field(..., description="Message role ('user' or 'assistant')")
    content: str = Field(..., description="Message text content")
    sources: Optional[List[SourceReference]] = Field(
        None,
        description="Optional list of source citations attached to assistant messages",
    )
    created_at: float = Field(..., description="Unix timestamp when message was created")


class ConversationDetail(BaseModel):
    """Full conversation metadata and ordered message history."""

    conversation_id: str = Field(..., description="Unique conversation identifier")
    title: str = Field(..., description="Conversation title")
    document_scope: str = Field(..., description="Document scope key for the conversation")
    created_at: float = Field(..., description="Unix timestamp when conversation was created")
    updated_at: float = Field(..., description="Unix timestamp when conversation was last updated")
    messages: List[ConversationMessage] = Field(
        default_factory=list,
        description="Ordered list of messages in the conversation",
    )


class HealthResponse(BaseModel):
    """Health status response."""

    status: str = Field("healthy", description="Application status")
    embedding_model_loaded: bool = Field(..., description="Whether embedding model is initialized in memory")
    documents_in_memory: int = Field(..., description="Number of documents currently indexed in memory")
