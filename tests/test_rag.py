"""Unit and integration tests for the RAG pipeline and Tool 2 (Document Retrieval)."""

from pathlib import Path
from typing import List

import numpy as np
import pymupdf
import pytest

from rag.chunking import chunk_pdf_pages
from rag.ingestion import extract_pdf_pages
from rag.retriever import index_pdf_document, retrieve_documents
from rag.vector_store import FaissVectorStore


class KeywordHashEmbedder:
    """Fast deterministic 16-dim offline embedder for unit tests (no model download)."""

    TERMS = [
        "revenue",
        "risk",
        "supply",
        "china",
        "cloud",
        "azure",
        "debt",
        "liquidity",
        "ai",
        "gpu",
        "automotive",
        "battery",
        "aws",
        "iphone",
        "services",
        "lawsuit",
    ]

    def _encode_one(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array([float(low.count(t)) for t in self.TERMS], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text).reshape(1, -1)


def _create_sample_pdf(path: Path, pages_text: List[str]) -> Path:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page()
        page.insert_text((50, 60), txt, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_extraction_chunking_metadata_filter_and_confidence(tmp_path: Path) -> None:
    aapl_pdf = _create_sample_pdf(
        tmp_path / "AAPL_sample.pdf",
        [
            "Apple Inc. Form 10-K. Risk factors include supply chain concentration in China and component shortages affecting iPhone revenue.",
            "Apple Services revenue grew strongly while maintaining cash liquidity and manageable debt.",
        ],
    )
    msft_pdf = _create_sample_pdf(
        tmp_path / "MSFT_sample.pdf",
        [
            "Microsoft Corporation Form 10-K. Cloud and Azure revenue expanded due to enterprise AI adoption.",
        ],
    )

    store = FaissVectorStore(index_dir=tmp_path / "faiss")
    emb = KeywordHashEmbedder()

    res1 = index_pdf_document(
        pdf_path=aapl_pdf,
        doc_id="aapl:2026",
        ticker="AAPL",
        company_name="Apple Inc.",
        doc_type="10-K",
        reporting_period="2026-09-26",
        source_url="https://www.sec.gov/example-aapl",
        vector_store=store,
        embedder=emb,
    )
    assert res1["status"] == "indexed"
    assert res1["chunks_added"] >= 2

    # Re-indexing same file should skip duplicates
    res_dup = index_pdf_document(
        pdf_path=aapl_pdf,
        doc_id="aapl:2026",
        ticker="AAPL",
        vector_store=store,
        embedder=emb,
    )
    assert res_dup["status"] == "already_indexed"

    index_pdf_document(
        pdf_path=msft_pdf,
        doc_id="msft:2026",
        ticker="MSFT",
        company_name="Microsoft Corporation",
        doc_type="10-K",
        reporting_period="2026-06-30",
        source_url="https://www.sec.gov/example-msft",
        vector_store=store,
        embedder=emb,
    )

    # Filtered retrieval for AAPL
    hit = retrieve_documents(
        query="supply chain risk in China",
        ticker="AAPL",
        confidence_threshold=0.3,
        vector_store=store,
        embedder=emb,
    )
    assert hit["sufficient_evidence"] is True
    assert all(p["ticker"] == "AAPL" for p in hit["passages"])
    assert hit["passages"][0]["pdf_page_number"] == 1
    assert hit["passages"][0]["source_url"] == "https://www.sec.gov/example-aapl"

    # Unrelated query should fail confidence threshold instead of hallucinating
    miss = retrieve_documents(
        query="banana recipe instructions",
        confidence_threshold=0.32,
        vector_store=store,
        embedder=emb,
    )
    assert miss["sufficient_evidence"] is False
    assert miss["passages"] == []

    # Query sharing boilerplate company name ("Apple's 10-K") but zero substantive term overlap
    bogus = retrieve_documents(
        query="What does Apple's 10-K say about its secret quantum teleportation division?",
        ticker="AAPL",
        confidence_threshold=0.10,
        vector_store=store,
        embedder=emb,
    )
    assert bogus["sufficient_evidence"] is False
    assert bogus["passages"] == []


def test_chunk_overlap_preserves_page_numbers() -> None:
    long_text = " ".join([f"word{i}" for i in range(450)])
    chunks = chunk_pdf_pages(
        pages=[{"pdf_page_number": 7, "text": long_text}],
        metadata={"doc_id": "d1", "ticker": "NVDA"},
        chunk_size=500,
        chunk_overlap=100,
    )
    assert len(chunks) >= 3
    assert all(c["pdf_page_number"] == 7 for c in chunks)
    assert all(c["ticker"] == "NVDA" for c in chunks)


def test_invalid_pdf_rejected(tmp_path: Path) -> None:
    fake = tmp_path / "not_a_pdf.pdf"
    fake.write_text("hello world", encoding="utf-8")
    with pytest.raises(ValueError, match="valid PDF"):
        extract_pdf_pages(fake)
