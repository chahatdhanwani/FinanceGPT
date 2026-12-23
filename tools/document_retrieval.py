"""Tool 2: Document Retrieval Tool.

Retrieves relevant evidence from ingested annual reports, Form 10-K filings,
and user-uploaded PDFs using the local PyMuPDF + SentenceTransformers + FAISS RAG pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag.retriever import ensure_manifest_pdfs_indexed, retrieve_documents
from rag.vector_store import FaissVectorStore


def run_document_retrieval_tool(
    query: str,
    ticker: Optional[str] = None,
    doc_type: Optional[str] = None,
    reporting_period: Optional[str] = None,
    top_k: int = 5,
    auto_index_manifest: bool = True,
    doc_ids: Optional[List[str]] = None,
    prefer_latest: bool = False,
) -> Dict[str, Any]:
    """Search indexed financial PDFs and return grounded passages with page & source citations."""
    if not query or not query.strip():
        return {
            "status": "error",
            "sufficient_evidence": False,
            "passages": [],
            "message": "A non-empty search query is required.",
        }

    store = FaissVectorStore()
    if auto_index_manifest and store.total_chunks == 0:
        ensure_manifest_pdfs_indexed(vector_store=store)

    return retrieve_documents(
        query=query.strip(),
        ticker=ticker,
        doc_type=doc_type,
        reporting_period=reporting_period,
        top_k=top_k,
        vector_store=store,
        doc_ids=doc_ids,
        prefer_latest=prefer_latest,
    )
