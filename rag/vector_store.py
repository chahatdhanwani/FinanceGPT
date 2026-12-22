"""Persistent FAISS vector store with metadata sidecar for filtered retrieval."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from config import settings

logger = logging.getLogger("finsight.rag.vector_store")


class FaissVectorStore:
    """Stores L2-normalized chunk embeddings in FAISS IndexFlatIP + JSON metadata."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self.index_dir = Path(index_dir) if index_dir else settings.faiss_index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "metadata.json"
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []
        self.indexed_docs: Dict[str, str] = {}  # doc_id -> sha256
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.chunks = data.get("chunks", [])
            self.indexed_docs = data.get("indexed_docs", {})
        else:
            self.index = None
            self.chunks = []
            self.indexed_docs = {}

    def save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        payload = {
            "indexed_docs": self.indexed_docs,
            "chunks": self.chunks,
        }
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.meta_path)

    def has_doc(self, doc_id: str, sha256: Optional[str] = None) -> bool:
        if doc_id not in self.indexed_docs:
            return False
        if sha256 is not None:
            return self.indexed_docs[doc_id] == sha256
        return True

    def add_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        doc_id: str,
        sha256: str,
    ) -> int:
        if not chunks or embeddings.size == 0:
            return 0
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        dim = int(embeddings.shape[1])
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.indexed_docs[doc_id] = sha256
        self.save()
        return len(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        ticker: Optional[str] = None,
        doc_type: Optional[str] = None,
        reporting_period: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search FAISS index with optional metadata pre/post-filtering."""
        if self.index is None or self.index.ntotal == 0:
            return []

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32)

        # Retrieve a broader candidate pool when metadata filters are active
        has_filter = any((ticker, doc_type, reporting_period))
        candidate_k = min(self.index.ntotal, max(top_k * 12, 80) if has_filter else top_k)

        scores, indices = self.index.search(query_vector, candidate_k)
        norm_ticker = ticker.strip().upper() if ticker else None
        norm_type = doc_type.strip().lower() if doc_type else None
        norm_period = reporting_period.strip() if reporting_period else None

        results: List[Tuple[Dict[str, Any], float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if norm_ticker and (chunk.get("ticker") or "").upper() != norm_ticker:
                continue
            if norm_type and (chunk.get("doc_type") or "").lower() != norm_type:
                continue
            if norm_period and norm_period not in (chunk.get("reporting_period") or ""):
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
