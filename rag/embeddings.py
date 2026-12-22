"""Local embedding wrapper using Sentence Transformers (zero API cost)."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List, Protocol

# Prevent OpenMP dual-runtime segfaults on macOS Apple Silicon (torch + faiss-cpu)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from config import settings

logger = logging.getLogger("finsight.rag.embeddings")


class Embedder(Protocol):
    """Protocol allowing clean dependency injection in offline tests."""

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        ...

    def embed_query(self, text: str) -> np.ndarray:
        ...


class LocalSentenceEmbedder:
    """Wraps a local SentenceTransformer model with L2-normalized float32 embeddings."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        from sentence_transformers import SentenceTransformer

        logger.info("Loading local SentenceTransformer model: %s", self.model_name)
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            logger.info("Model not in local cache; downloading %s from HuggingFace Hub...", self.model_name)
            self._model = SentenceTransformer(self.model_name)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode(
            [text],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32)


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None) -> LocalSentenceEmbedder:
    """Cached singleton embedder to avoid reloading weights on every query."""
    return LocalSentenceEmbedder(model_name=model_name)
