"""LangGraph state schema for FinSight."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class FinSightState(TypedDict, total=False):
    """Stateful workflow container passed across all LangGraph nodes."""

    session_id: str
    user_query: str
    conversation_history: List[Dict[str, str]]
    identified_companies: List[str]
    analysis_intent: str
    uploaded_docs: List[Dict[str, Any]]
    uploaded_only: bool
    scope_mode: str
    selected_source_ids: List[str]
    selected_sources: List[Dict[str, Any]]

    # LangGraph working message list for Gemini tool calling
    messages: Annotated[List[BaseMessage], add_messages]

    # Operational trace & structured tool outputs
    tool_calls_log: List[Dict[str, Any]]
    financial_data: Dict[str, Dict[str, Any]]
    calculated_metrics: Dict[str, Any]
    document_evidence: List[Dict[str, Any]]
    news_evidence: List[Dict[str, Any]]
    source_references: List[Dict[str, Any]]

    # Mandatory verification & loop guardrails
    verification_status: Dict[str, Any]
    retry_count: int
    iteration_count: int

    # Observability & final outputs
    token_usage: Dict[str, Any]
    errors: List[str]
    final_response: str
    structured_report: Dict[str, Any]
