"""PDF extraction and text preprocessing using PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List

import pymupdf

MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB safety cap


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and strip repeated control artifacts from extracted PDF text."""
    text = text.replace("\x00", " ")
    lines: List[str] = []
    for line in text.splitlines():
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        if normalized:
            lines.append(normalized)
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def extract_pdf_pages(pdf_path: Path) -> List[Dict[str, Any]]:
    """Validate and extract cleaned text page-by-page from a PDF file.

    Returns a list of dicts: `{"pdf_page_number": int, "text": str}`.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds {MAX_PDF_BYTES // (1024 * 1024)} MB limit.")

    with path.open("rb") as fh:
        header = fh.read(5)
    if header != b"%PDF-":
        raise ValueError(f"File does not appear to be a valid PDF: {path.name}")

    pages: List[Dict[str, Any]] = []
    doc = pymupdf.open(str(path))
    try:
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            if len(cleaned) >= 20:
                pages.append({"pdf_page_number": idx, "text": cleaned})
    finally:
        doc.close()

    if not pages:
        raise ValueError(f"No extractable text found in PDF (may be scanned/image-only): {path.name}")
    return pages
