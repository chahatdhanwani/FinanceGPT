"""High-level RAG indexing and confidence-gated retrieval."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.storage import load_manifest, upsert_manifest_entry
from config import DEMO_COMPANIES, PROJECT_ROOT, settings
from rag.chunking import chunk_pdf_pages
from rag.embeddings import Embedder, get_embedder
from rag.ingestion import compute_sha256, extract_pdf_pages
from rag.vector_store import FaissVectorStore

logger = logging.getLogger("finsight.rag.retriever")


def index_pdf_document(
    pdf_path: Path,
    doc_id: str,
    ticker: str = "",
    company_name: str = "",
    doc_type: str = "uploaded_pdf",
    reporting_period: str = "unknown",
    title: str = "",
    source_url: str = "",
    data_origin: str = "live",
    vector_store: Optional[FaissVectorStore] = None,
    embedder: Optional[Embedder] = None,
) -> Dict[str, Any]:
    """Extract, chunk, embed, and store a PDF document in FAISS."""
    path = Path(pdf_path)
    sha256 = compute_sha256(path)
    store = vector_store or FaissVectorStore()

    if store.has_doc(doc_id, sha256=sha256):
        return {
            "doc_id": doc_id,
            "status": "already_indexed",
            "chunks_added": 0,
            "total_chunks": store.total_chunks,
        }

    pages = extract_pdf_pages(path)
    meta = {
        "doc_id": doc_id,
        "ticker": ticker.upper() if ticker else "",
        "company_name": company_name,
        "doc_type": doc_type,
        "reporting_period": reporting_period,
        "filename": path.name,
        "title": title or path.name,
        "source_url": source_url,
        "data_origin": data_origin,
    }
    chunks = chunk_pdf_pages(pages, metadata=meta)
    if not chunks:
        raise ValueError(f"No chunks produced from {path.name}")

    emb = embedder or get_embedder()
    vectors = emb.embed_documents([c["text"] for c in chunks])
    added = store.add_chunks(chunks, vectors, doc_id=doc_id, sha256=sha256)
    return {
        "doc_id": doc_id,
        "status": "indexed",
        "pages_extracted": len(pages),
        "chunks_added": added,
        "total_chunks": store.total_chunks,
    }


def ensure_manifest_pdfs_indexed(
    vector_store: Optional[FaissVectorStore] = None,
    embedder: Optional[Embedder] = None,
) -> Dict[str, Any]:
    """Index any downloaded PDFs listed in `dataset_manifest.json` not yet in FAISS."""
    store = vector_store or FaissVectorStore()
    manifest = load_manifest()
    indexed_now = 0
    skipped = 0
    failed = 0

    for entry in manifest.get("entries", []):
        if entry.get("doc_type") not in ("10-K", "annual_report", "uploaded_pdf"):
            continue
        rel_path = entry.get("local_path")
        if not rel_path:
            continue
        abs_path = Path(rel_path) if Path(rel_path).is_absolute() else PROJECT_ROOT / rel_path
        if not abs_path.exists():
            continue
        doc_id = entry["id"]
        sha = entry.get("sha256") or compute_sha256(abs_path)
        if store.has_doc(doc_id, sha256=sha):
            skipped += 1
            continue
        try:
            res = index_pdf_document(
                pdf_path=abs_path,
                doc_id=doc_id,
                ticker=entry.get("ticker", ""),
                company_name=entry.get("company_name", ""),
                doc_type=entry.get("doc_type", "10-K"),
                reporting_period=entry.get("reporting_period_or_date", "unknown"),
                title=entry.get("title", abs_path.name),
                source_url=entry.get("source_url", ""),
                data_origin=entry.get("data_origin", "live"),
                vector_store=store,
                embedder=embedder,
            )
            if res["status"] == "indexed":
                indexed_now += 1
                entry_copy = dict(entry)
                entry_copy["ingestion_status"] = "ingested"
                upsert_manifest_entry(entry_copy)
        except Exception as exc:
            logger.warning("Failed indexing %s: %s", doc_id, exc)
            failed += 1

    return {
        "indexed_now": indexed_now,
        "skipped_existing": skipped,
        "failed": failed,
        "total_chunks": store.total_chunks,
    }


_GENERIC_RAG_STOPWORDS = {
    "what", "does", "about", "from", "with", "that", "this", "their", "there", "which",
    "where", "when", "have", "been", "into", "over", "under", "form", "annual", "report",
    "reports", "filing", "filings", "company", "companies", "disclose", "discloses",
    "disclosed", "mention", "mentions", "state", "states", "tell", "say", "says",
    "apple", "microsoft", "nvidia", "amazon", "tesla", "inc", "corp", "corporation",
}


def _has_substantive_term_overlap(query: str, passages: List[Dict[str, Any]], ticker: Optional[str]) -> bool:
    """Verify at least one specific non-boilerplate query term appears in retrieved passages."""
    tokens = set(re.findall(r"[a-z]{4,}", (query or "").lower()))
    stop = set(_GENERIC_RAG_STOPWORDS)
    if ticker:
        stop.add(ticker.lower())
        if ticker.upper() in DEMO_COMPANIES:
            for part in re.findall(r"[a-z]+", DEMO_COMPANIES[ticker.upper()].name.lower()):
                stop.add(part)
    content_terms = tokens - stop
    if len(content_terms) < 2:
        return True
    combined_text = " ".join((p.get("text") or "").lower() for p in passages)
    return any(term in combined_text for term in content_terms)


def retrieve_documents(
    query: str,
    ticker: Optional[str] = None,
    doc_type: Optional[str] = None,
    reporting_period: Optional[str] = None,
    top_k: Optional[int] = None,
    confidence_threshold: Optional[float] = None,
    vector_store: Optional[FaissVectorStore] = None,
    embedder: Optional[Embedder] = None,
    doc_ids: Optional[List[str]] = None,
    prefer_latest: bool = False,
) -> Dict[str, Any]:
    """Retrieve semantically relevant document chunks with confidence gating."""
    k = top_k or settings.retrieval_top_k
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else settings.retrieval_confidence_threshold
    )
    store = vector_store or FaissVectorStore()
    if store.total_chunks == 0:
        return {
            "status": "no_documents",
            "sufficient_evidence": False,
            "confidence_threshold": threshold,
            "top_score": 0.0,
            "passages": [],
            "message": "No documents are currently indexed in the vector store.",
        }

    emb = embedder or get_embedder()
    q_vec = emb.embed_query(query)
    if doc_ids and len(doc_ids) >= 2:
        per_doc_k = max(2, (k + len(doc_ids) - 1) // len(doc_ids))
        matches = []
        for did in doc_ids:
            matches.extend(
                store.search(
                    query_vector=q_vec,
                    top_k=per_doc_k,
                    ticker=ticker,
                    doc_type=doc_type,
                    reporting_period=reporting_period,
                    doc_ids=[did],
                    prefer_latest=prefer_latest,
                )
            )
    else:
        matches = store.search(
            query_vector=q_vec,
            top_k=k,
            ticker=ticker,
            doc_type=doc_type,
            reporting_period=reporting_period,
            doc_ids=doc_ids,
            prefer_latest=prefer_latest,
        )

    if not matches:
        return {
            "status": "insufficient_evidence",
            "sufficient_evidence": False,
            "confidence_threshold": threshold,
            "top_score": 0.0,
            "passages": [],
            "message": "No document chunks matched the specified metadata filters.",
        }

    top_score = max(score for _, score in matches)
    # In explicit doc_ids scope (selected/uploaded), generic queries like "compare both and summarise"
    # must still retrieve balanced passages without failing semantic/keyword thresholds.
    effective_threshold = 0.0 if doc_ids else threshold
    qualified = [(chunk, score) for chunk, score in matches if score >= effective_threshold]

    if not qualified:
        return {
            "status": "insufficient_evidence",
            "sufficient_evidence": False,
            "confidence_threshold": threshold,
            "top_score": round(float(top_score), 4),
            "passages": [],
            "message": (
                f"Top similarity score ({top_score:.3f}) is below configured confidence threshold "
                f"({threshold:.2f}). Sufficient grounded document evidence is unavailable."
            ),
        }

    passages: List[Dict[str, Any]] = []
    for chunk, score in qualified:
        passages.append(
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "ticker": chunk.get("ticker", ""),
                "company_name": chunk.get("company_name", ""),
                "doc_type": chunk.get("doc_type", ""),
                "reporting_period": chunk.get("reporting_period", ""),
                "document_name": chunk.get("filename", ""),
                "title": chunk.get("title", ""),
                "pdf_page_number": chunk.get("pdf_page_number"),
                "pagination_note": chunk.get("pagination_note", ""),
                "source_url": chunk.get("source_url", ""),
                "similarity_score": round(float(score), 4),
                "text": chunk["text"],
            }
        )

    if not doc_ids and top_score < 0.65 and not _has_substantive_term_overlap(query, passages, ticker):
        return {
            "status": "insufficient_evidence",
            "sufficient_evidence": False,
            "confidence_threshold": threshold,
            "top_score": round(float(top_score), 4),
            "passages": [],
            "message": (
                f"Retrieved passages (top score {top_score:.3f}) did not contain any specific query terms; "
                "sufficient grounded document evidence is unavailable."
            ),
        }

    return {
        "status": "ok",
        "sufficient_evidence": True,
        "confidence_threshold": threshold,
        "top_score": round(float(top_score), 4),
        "passages": passages,
        "message": f"Retrieved {len(passages)} passage(s) above confidence threshold {threshold:.2f}.",
    }
