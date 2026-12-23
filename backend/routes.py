"""Modular FastAPI routes for FinSight."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from agents.orchestrator import verify_gemini_model
from agents.workflow import run_finsight_query
from backend.reports import build_markdown_report, build_pdf_report
from backend.schemas import NewsIngestRequest, QueryRequest, QueryResponse, ReportExportRequest
from backend.storage import SQLiteStore, load_manifest, remove_manifest_entry, upsert_manifest_entry
from config import DEMO_COMPANIES, settings
from rag.retriever import index_pdf_document
from rag.vector_store import FaissVectorStore
from tools.financial_calculator import run_financial_calculation_tool
from tools.financial_data import fetch_company_financials, search_company_tickers
from tools.news_research import ingest_news_url, remove_ingested_article

logger = logging.getLogger("finsight.backend.routes")
router = APIRouter()

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _get_store() -> SQLiteStore:
    return SQLiteStore()


@router.get("/health")
def health_check() -> Dict[str, Any]:
    store = _get_store()
    vs = FaissVectorStore()
    return {
        "status": "ok",
        "gemini_configured": settings.has_gemini_key,
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.embedding_model,
        "indexed_chunks": vs.total_chunks,
        "cache_stats": store.cache_stats(),
        "demo_companies": list(DEMO_COMPANIES.keys()),
    }


@router.get("/health/gemini")
def gemini_model_check() -> Dict[str, Any]:
    return verify_gemini_model()


@router.get("/companies/search")
def search_companies(q: str, max_results: int = 6) -> Dict[str, Any]:
    store = _get_store()
    return search_company_tickers(query=q, max_results=max_results, store=store)


@router.get("/companies/{ticker}")
def get_company_overview(ticker: str, periods: int = 3) -> Dict[str, Any]:
    store = _get_store()
    fin = fetch_company_financials(ticker=ticker, periods=periods, include_price_history=True, store=store)
    if not fin.get("valid"):
        raise HTTPException(status_code=404, detail=fin.get("error", f"Ticker '{ticker}' not found."))
    calc = run_financial_calculation_tool({fin["ticker"]: fin})
    return {
        "financial_data": fin,
        "calculated_metrics": calc.get("companies", {}).get(fin["ticker"], {}),
    }


@router.post("/query", response_model=QueryResponse)
def execute_agent_query(req: QueryRequest) -> QueryResponse:
    if not settings.has_gemini_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in local .env. Add a free-tier Google AI Studio key to run agent queries.",
        )

    store = _get_store()
    session = store.get_session(req.session_id) if req.session_id else None
    if not session:
        session = store.create_session(title=req.query[:60], session_id=req.session_id)
    sid = session["session_id"]

    history = store.get_messages(sid, limit=10)
    prior_tickers = session.get("last_tickers", [])

    # Resolve uploaded PDFs & user-selected sources (PDFs + news articles) from manifest
    manifest_entries = load_manifest().get("entries", [])
    all_uploads = [
        {
            "doc_id": e.get("id"),
            "filename": e.get("title"),
            "ticker": e.get("ticker", ""),
            "company_name": e.get("company_name", ""),
        }
        for e in manifest_entries
        if e.get("doc_type") == "uploaded_pdf"
    ]

    scope_mode = "selected" if req.scope_mode == "selected" else "all"
    sel_ids = list(req.selected_source_ids or req.uploaded_doc_ids or [])
    if req.uploaded_doc_ids and not req.selected_source_ids:
        sel_set = set(req.uploaded_doc_ids)
        uploaded_docs = [u for u in all_uploads if u.get("doc_id") in sel_set]
    else:
        uploaded_docs = all_uploads

    selected_sources = []
    if sel_ids:
        sel_set = set(sel_ids)
        for e in manifest_entries:
            if e.get("id") in sel_set:
                selected_sources.append(
                    {
                        "id": e.get("id"),
                        "title": e.get("title"),
                        "doc_type": e.get("doc_type"),
                        "ticker": e.get("ticker", ""),
                        "company_name": e.get("company_name", ""),
                        "source_url": e.get("source_url", ""),
                        "ingestion_status": e.get("ingestion_status", ""),
                    }
                )

    try:
        result = run_finsight_query(
            user_query=req.query,
            session_id=sid,
            conversation_history=history,
            prior_tickers=prior_tickers,
            uploaded_docs=uploaded_docs,
            scope_mode=scope_mode,
            selected_sources=selected_sources,
        )
    except Exception as exc:
        logger.exception("Agent query execution failed")
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

    # Persist conversation turn & execution trace
    store.append_message(sid, "user", req.query)
    store.append_message(
        sid,
        "assistant",
        result.get("final_response", ""),
        metadata={
            "identified_companies": result.get("identified_companies", []),
            "verification_passed": (result.get("verification_status") or {}).get("passed", False),
        },
    )
    if result.get("identified_companies"):
        store.update_session_context(sid, last_tickers=result["identified_companies"])

    tok = result.get("token_usage", {}) or {}
    store.save_trace(
        session_id=sid,
        user_query=req.query,
        tools_invoked=result.get("tool_calls_log", []),
        verification_status=result.get("verification_status", {}),
        retry_count=int(result.get("retry_count", 0)),
        duration_ms=float(result.get("duration_ms", 0.0)),
        input_tokens=int(tok.get("input_tokens", 0)),
        output_tokens=int(tok.get("output_tokens", 0)),
        estimated_cost_usd=float(tok.get("estimated_cost_usd", 0.0)),
        model_name=str(tok.get("model", settings.gemini_model)),
        error_message="; ".join(result.get("errors", [])) or None,
    )

    return QueryResponse(
        session_id=sid,
        user_query=req.query,
        identified_companies=result.get("identified_companies", []),
        analysis_intent=result.get("analysis_intent", "general"),
        final_response=result.get("final_response", ""),
        financial_data=result.get("financial_data", {}),
        calculated_metrics=result.get("calculated_metrics", {}),
        document_evidence=result.get("document_evidence", []),
        news_evidence=result.get("news_evidence", []),
        source_references=result.get("source_references", []),
        verification_status=result.get("verification_status", {}),
        tool_calls_log=result.get("tool_calls_log", []),
        retry_count=int(result.get("retry_count", 0)),
        token_usage=tok,
        duration_ms=float(result.get("duration_ms", 0.0)),
        structured_report=result.get("structured_report", {}),
    )


@router.post("/ingest/pdf")
async def upload_and_index_pdf(
    file: UploadFile = File(...),
    ticker: str = Form(default=""),
    company_name: str = Form(default=""),
    doc_type: str = Form(default="uploaded_pdf"),
    reporting_period: str = Form(default="unknown"),
) -> Dict[str, Any]:
    raw_name = Path(file.filename or "document.pdf").name
    safe_name = _SAFE_FILENAME_RE.sub("_", raw_name)
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF file exceeds 50 MB limit.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    dest_path = settings.uploads_dir / safe_name
    dest_path.write_bytes(content)

    sha = hashlib.sha256(content).hexdigest()
    clean_ticker = ticker.strip().upper()
    vs = FaissVectorStore()
    existing_doc_id = vs.find_doc_by_sha256(sha)
    doc_id = existing_doc_id or f"upload:{clean_ticker or 'GEN'}:{sha[:12]}"

    period_val = reporting_period.strip()
    if not period_val or period_val.lower() == "unknown":
        m_date = re.search(r"(\d{4}-\d{2}-\d{2})", safe_name)
        period_val = m_date.group(1) if m_date else "Unknown"

    if existing_doc_id:
        idx_res = {
            "doc_id": doc_id,
            "status": "already_indexed",
            "chunks_added": 0,
            "total_chunks": vs.total_chunks,
        }
    else:
        try:
            idx_res = index_pdf_document(
                pdf_path=dest_path,
                doc_id=doc_id,
                ticker=clean_ticker,
                company_name=company_name.strip() or (DEMO_COMPANIES[clean_ticker].name if clean_ticker in DEMO_COMPANIES else clean_ticker),
                doc_type=doc_type.strip() or "uploaded_pdf",
                reporting_period=period_val,
                title=safe_name,
                source_url=f"local_upload://{safe_name}",
                data_origin="live",
                vector_store=vs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if not existing_doc_id:
        upsert_manifest_entry(
            {
                "id": doc_id,
                "company_name": company_name.strip() or clean_ticker or "Uploaded Document",
                "ticker": clean_ticker,
                "title": safe_name,
                "source_url": f"local_upload://{safe_name}",
                "reporting_period_or_date": period_val,
                "doc_type": doc_type.strip() or "uploaded_pdf",
                "local_path": str(dest_path),
                "sha256": sha,
                "ingestion_status": "ingested",
                "data_origin": "live",
            }
        )
    return {
        "status": "ok",
        "filename": safe_name,
        "reused_existing": idx_res.get("status") == "already_indexed",
        **idx_res,
    }


@router.post("/ingest/news")
def ingest_news_article(req: NewsIngestRequest) -> Dict[str, Any]:
    res = ingest_news_url(url=req.url, ticker=req.ticker, company_name=req.company_name)
    if res.get("status") in ("blocked", "paywalled_or_restricted"):
        raise HTTPException(status_code=400, detail=res.get("error"))
    if res.get("status") == "error":
        raise HTTPException(status_code=502, detail=res.get("error"))
    return res


@router.get("/manifest")
def get_dataset_manifest() -> Dict[str, Any]:
    return load_manifest()


@router.get("/sources")
def list_sources() -> Dict[str, Any]:
    """Return separated user-added sources (`my_sources`) and preloaded KB entries."""
    entries = load_manifest().get("entries", [])
    my_sources = []
    preloaded_kb = []
    for e in entries:
        is_user_pdf = e.get("doc_type") == "uploaded_pdf"
        is_user_news = e.get("doc_type") == "news_article" and str(e.get("local_path", "")).startswith("data/news_articles/ingested_urls.json")
        if is_user_pdf or is_user_news:
            my_sources.append(e)
        else:
            preloaded_kb.append(e)
    return {"my_sources": my_sources, "preloaded_kb": preloaded_kb}


@router.delete("/sources/{source_id:path}")
def delete_user_source(source_id: str) -> Dict[str, Any]:
    """Remove a user-added source from manifest and ingested URLs storage."""
    removed_manifest = remove_manifest_entry(source_id)
    removed_article = remove_ingested_article(source_id)
    if not removed_manifest and not removed_article:
        raise HTTPException(status_code=404, detail=f"Source '{source_id}' not found.")
    return {"status": "removed", "source_id": source_id}


@router.get("/sessions")
def list_sessions() -> Dict[str, Any]:
    return {"sessions": _get_store().list_sessions()}


@router.post("/sessions")
def create_session(title: str = "New Research Session") -> Dict[str, Any]:
    return _get_store().create_session(title=title)


@router.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str) -> Dict[str, Any]:
    store = _get_store()
    sess = store.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session": sess, "messages": store.get_messages(session_id, limit=50)}


@router.post("/reports/export/markdown")
def export_markdown_report(req: ReportExportRequest) -> Response:
    md_text = build_markdown_report(req.title, req.structured_report)
    return Response(
        content=md_text.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="financegpt_report.md"'},
    )


@router.post("/reports/export/pdf")
def export_pdf_report(req: ReportExportRequest) -> Response:
    pdf_bytes = build_pdf_report(req.title, req.structured_report)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="financegpt_report.pdf"'},
    )
