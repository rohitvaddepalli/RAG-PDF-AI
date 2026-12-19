"""Configuration settings for the RAG PDF AI backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_BACKEND_DIR = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> Path:
    return Path(os.getenv("RAG_DATA_DIR", str(_BACKEND_DIR / "data")))


def _parse_bool_env(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


class Settings:
    """Application configuration loaded from environment variables."""

    # LLM & embedding models
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Upload & chunking limits
    MAX_FILE_SIZE_BYTES: int = int(
        os.getenv("MAX_FILE_SIZE_BYTES", str(200 * 1024 * 1024))
    )
    # Small PDFs index inline for immediate 201 responses; larger ones queue asynchronously.
    SYNC_UPLOAD_MAX_BYTES: int = int(
        os.getenv("SYNC_UPLOAD_MAX_BYTES", str(5 * 1024 * 1024))
    )
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "650"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval & reranking
    RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.20"))
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "4"))
    CANDIDATE_TOP_K: int = int(os.getenv("CANDIDATE_TOP_K", "24"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    ENABLE_RERANKER: bool = _parse_bool_env("ENABLE_RERANKER", "true")
    RERANKER_MODEL_NAME: str = os.getenv(
        "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Semantic cache & section summaries
    SEMANTIC_CACHE_THRESHOLD: float = float(
        os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95")
    )
    SEMANTIC_CACHE_TTL_SECONDS: int = int(
        os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "86400")
    )
    SECTION_SUMMARY_WINDOW: int = int(os.getenv("SECTION_SUMMARY_WINDOW", "20"))

    # Storage paths (populated below and refreshed per instance in __init__)
    DATA_DIR: Path
    DB_PATH: Path
    PDF_DIR: Path
    HNSW_DIR: Path

    def __init__(self) -> None:
        self.DATA_DIR = _resolve_data_dir()
        self.DB_PATH = self.DATA_DIR / "rag.db"
        self.PDF_DIR = self.DATA_DIR / "pdfs"
        self.HNSW_DIR = self.DATA_DIR / "hnsw"


settings = Settings()

