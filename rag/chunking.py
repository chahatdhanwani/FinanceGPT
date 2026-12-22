"""Document chunking using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings


def chunk_pdf_pages(
    pages: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Split extracted PDF pages into overlapping chunks while preserving page and source metadata."""
    c_size = chunk_size or settings.chunk_size
    c_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=c_size,
        chunk_overlap=c_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0
    for page in pages:
        page_num = int(page["pdf_page_number"])
        page_text = page["text"]
        splits = splitter.split_text(page_text)
        for text_piece in splits:
            piece = text_piece.strip()
            if len(piece) < 40:
                continue
            chunks.append(
                {
                    "chunk_id": f"{metadata['doc_id']}:p{page_num}:c{chunk_idx}",
                    "doc_id": metadata["doc_id"],
                    "ticker": (metadata.get("ticker") or "").upper(),
                    "company_name": metadata.get("company_name") or "",
                    "doc_type": metadata.get("doc_type") or "10-K",
                    "reporting_period": metadata.get("reporting_period") or "unknown",
                    "filename": metadata.get("filename") or "",
                    "title": metadata.get("title") or metadata.get("filename") or "",
                    "source_url": metadata.get("source_url") or "",
                    "pdf_page_number": page_num,
                    "pagination_note": metadata.get(
                        "pagination_note",
                        "Page number refers to local PDF (converted from SEC EDGAR HTML if 10-K).",
                    ),
                    "data_origin": metadata.get("data_origin") or "live",
                    "chunk_index": chunk_idx,
                    "text": piece,
                }
            )
            chunk_idx += 1
    return chunks
