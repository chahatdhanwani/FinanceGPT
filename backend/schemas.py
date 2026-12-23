"""Pydantic request and response schemas for the FinSight FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    uploaded_doc_ids: Optional[List[str]] = None
    scope_mode: str = Field(default="all")  # "all" | "selected"
    selected_source_ids: Optional[List[str]] = None


class QueryResponse(BaseModel):
    session_id: str
    user_query: str
    identified_companies: List[str]
    analysis_intent: str
    final_response: str
    financial_data: Dict[str, Any] = Field(default_factory=dict)
    calculated_metrics: Dict[str, Any] = Field(default_factory=dict)
    document_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    news_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    source_references: List[Dict[str, Any]] = Field(default_factory=list)
    verification_status: Dict[str, Any] = Field(default_factory=dict)
    tool_calls_log: List[Dict[str, Any]] = Field(default_factory=list)
    retry_count: int = 0
    token_usage: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    structured_report: Dict[str, Any] = Field(default_factory=dict)


class NewsIngestRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=1000)
    ticker: Optional[str] = Field(default=None, max_length=12)
    company_name: Optional[str] = Field(default=None, max_length=120)


class ReportExportRequest(BaseModel):
    title: str = Field(default="FinanceGPT Financial Research Report", max_length=160)
    structured_report: Dict[str, Any]
