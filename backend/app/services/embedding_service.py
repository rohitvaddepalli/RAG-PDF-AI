"""Service for generating local dense embeddings using SentenceTransformers."""

from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


_DEFAULT_EMBEDDING_DIM = 384  # Output width of all-MiniLM-L6-v2.


class EmbeddingService:
    """Lazy-loading wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    def load_model(self) -> None:
        """Load the SentenceTransformer weights into memory if not already loaded."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

    @property
    def is_loaded(self) -> bool:
        """Return True when the embedding model is initialized in memory."""
        return self._model is not None

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode document chunks into L2-normalized float32 vectors."""
        if self._model is None:
            self.load_model()

        if not texts:
            return np.empty((0, _DEFAULT_EMBEDDING_DIM), dtype=np.float32)

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a 1D L2-normalized float32 vector."""
        if self._model is None:
            self.load_model()

        cleaned_query = query.strip()
        vector = self._model.encode(
            cleaned_query,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vector.astype(np.float32).flatten()


embedding_service = EmbeddingService()
