"""Local embedding generation service using Sentence Transformers."""

from __future__ import annotations

import threading
from typing import Dict, List


class EmbeddingService:
    """Thread-safe wrapper around SentenceTransformer embedding models."""

    _model_cache: Dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name

    def _get_model(self):
        with self._lock:
            if self.model_name not in self._model_cache:
                from sentence_transformers import SentenceTransformer

                try:
                    # Prefer locally cached weights first to avoid network stalls
                    self._model_cache[self.model_name] = SentenceTransformer(
                        self.model_name, local_files_only=True
                    )
                except Exception:
                    self._model_cache[self.model_name] = SentenceTransformer(self.model_name)
            return self._model_cache[self.model_name]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate normalized L2 embeddings for a list of strings."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized L2 embedding for a single query string."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty when generating embeddings.")
        return self.embed_texts([cleaned])[0]
