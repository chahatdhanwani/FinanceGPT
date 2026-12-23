"""Stateful LangGraph workflow for FinSight.

Graph topology:
    parse_context -> agent_reason <-> execute_tools -> verify -> (agent_reason | generate_response) -> END
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agents.orchestrator import (
    build_agent_tools,
    estimate_cost_usd,
    extract_token_usage,
    extract_tickers_and_intent,
    get_gemini_llm,
    invoke_with_backoff,
)
from agents.prompts import CONCEPTUAL_SYSTEM_PROMPT, ORCHESTRATOR_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT
from agents.state import FinSightState
from agents.verification import audit_final_response, run_verification_node
from config import settings

logger = logging.getLogger("finsight.agents.workflow")


def _message_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _sanitize_markdown_output(text: str) -> str:
    """Clean minor LLM formatting artifacts (backticked links, local_upload://, stray dots, KaTeX backslash numbers)."""
    out = text or ""
    # Unwrap backticked markdown links: `[Title](https://...)` -> [Title](https://...)
    out = re.sub(r"`(\[[^\]]+\]\(https?://[^)]+\))`", r"\1", out)
    # Replace local_upload:// links with plain label
    out = re.sub(r"\[([^\]]+)\]\((?:https?://[^/]+/)?local_upload://[^)]+\)", r"\1", out)
    # Remove stray leading dot before filenames in brackets: [.ABNB_10K_... -> [ABNB_10K_...
    out = re.sub(r"\[\.([A-Za-z0-9_-]+\.pdf)", r"[\1", out)
    # Fix stray backslash before currency numbers produced by LaTeX confusion: \14,719,000,000$ -> $14,719,000,000
    out = re.sub(r"(?<!\\)\\(\d[\d,]*(?:\.\d+)?)\$?", r"$\1", out)
    return out


def _balance_document_evidence(doc_ev: List[Dict[str, Any]], limit: int = 8) -> List[Dict[str, Any]]:
    """Select passages round-robin across tickers/doc_ids so one company doesn't crowd out another."""
    if len(doc_ev) <= limit:
        return doc_ev
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for item in doc_ev:
        key = item.get("ticker") or item.get("doc_id") or "other"
        buckets.setdefault(key, []).append(item)
    balanced: List[Dict[str, Any]] = []
    for r_idx in range(limit):
        for k in buckets:
            if r_idx < len(buckets[k]):
                balanced.append(buckets[k][r_idx])
                if len(balanced) >= limit:
                    return balanced
    return balanced


def build_finsight_graph(
    shared_ctx: Dict[str, Any],
    llm_factory: Optional[Callable[[], Any]] = None,
):
    """Build and compile the FinSight LangGraph StateGraph."""
    tools = build_agent_tools(shared_ctx)
    tools_by_name = {t.name: t for t in tools}

    def _get_llm():
        if llm_factory is not None:
            return llm_factory()
        return get_gemini_llm()

    def parse_context_node(state: FinSightState) -> Dict[str, Any]:
        query = state.get("user_query", "")
        history = state.get("conversation_history", []) or []
        prior_tickers = state.get("identified_companies", []) or []
        uploaded_docs = state.get("uploaded_docs", []) or []
        if uploaded_docs:
            shared_ctx["uploaded_docs"] = uploaded_docs
        scope_mode = state.get("scope_mode", "all") or "all"
        selected_sources = state.get("selected_sources", []) or []
        shared_ctx["scope_mode"] = scope_mode
        shared_ctx["selected_sources"] = selected_sources
        tickers, intent, uploaded_only = extract_tickers_and_intent(
            query,
            prior_tickers=prior_tickers,
            has_uploaded_docs=bool(uploaded_docs),
            scope_mode=scope_mode,
            selected_sources=selected_sources,
        )

        msgs: List[Any] = [SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT)]
        # Bounded conversational window (last 6 messages)
        for turn in history[-6:]:
            role = turn.get("role", "user")
            content = (turn.get("content") or "")[:1200]
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))

        hint_parts: List[str] = []
        if tickers:
            hint_parts.append(f"Detected tickers: {', '.join(tickers)}")
        hint_parts.append(f"Intent: {intent}")
        hint_parts.append(f"scope_mode={scope_mode}")
        if scope_mode == "selected":
            sel_lines = [
                f"[{idx}] {'Article' if s.get('doc_type') == 'news_article' else 'PDF'}: \"{s.get('title')}\" (id={s.get('id')})"
                for idx, s in enumerate(selected_sources, start=1)
            ]
            hint_parts.append("Selected sources ONLY (in exact order): " + "; ".join(sel_lines or ["NONE"]))
            hint_parts.append(
                "IMPORTANT: scope_mode=selected — ALWAYS call news_research (if any Article is selected) "
                "and/or document_retrieval (if any PDF is selected) BEFORE answering. Do NOT ask for company tickers or call financial_data."
            )
        elif uploaded_docs:
            up_summary = "; ".join(f"{d.get('filename')} (ticker={d.get('ticker') or 'N/A'}, doc_id={d.get('doc_id')})" for d in uploaded_docs[-5:])
            hint_parts.append(f"Session uploaded PDFs: [{up_summary}]")
            if uploaded_only:
                hint_parts.append("IMPORTANT: User asked about uploaded documents — call `document_retrieval` with `uploaded_only=True`!")
        context_hint = f"\n[{' | '.join(hint_parts)}]"
        msgs.append(HumanMessage(content=f"{query}{context_hint}"))

        return {
            "identified_companies": tickers,
            "analysis_intent": intent,
            "uploaded_only": uploaded_only,
            "messages": msgs,
            "iteration_count": 0,
            "retry_count": 0,
            "tool_calls_log": [],
            "errors": [],
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0, "model": settings.gemini_model},
        }

    def agent_reason_node(state: FinSightState) -> Dict[str, Any]:
        iteration = int(state.get("iteration_count", 0))
        if iteration >= settings.max_agent_iterations:
            return {
                "messages": [AIMessage(content="Reached maximum agent iteration limit; proceeding to verification.")],
                "errors": list(state.get("errors", [])) + [f"Stopped tool loop at MAX_AGENT_ITERATIONS={settings.max_agent_iterations}."],
            }

        llm = _get_llm()
        llm_with_tools = llm.bind_tools(tools)
        response = invoke_with_backoff(llm_with_tools, state["messages"])

        tok = extract_token_usage(response)
        prev_usage = dict(state.get("token_usage", {}) or {})
        in_total = int(prev_usage.get("input_tokens", 0)) + tok["input_tokens"]
        out_total = int(prev_usage.get("output_tokens", 0)) + tok["output_tokens"]

        return {
            "messages": [response],
            "iteration_count": iteration + 1,
            "token_usage": {
                "input_tokens": in_total,
                "output_tokens": out_total,
                "estimated_cost_usd": estimate_cost_usd(in_total, out_total),
                "model": settings.gemini_model,
            },
        }

    def execute_tools_node(state: FinSightState) -> Dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        tool_messages: List[ToolMessage] = []
        logs = list(state.get("tool_calls_log", []) or [])
        errors = list(state.get("errors", []) or [])

        def _invoke_one(tc: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            t0 = time.perf_counter()
            tool_fn = tools_by_name.get(name)
            if tool_fn is None:
                dur = round((time.perf_counter() - t0) * 1000, 1)
                return {"tool": name, "args": args, "status": "error", "duration_ms": dur, "error": f"Unknown tool: {name}"}, f"Error: unknown tool '{name}'."
            try:
                out = tool_fn.invoke(args)
                dur = round((time.perf_counter() - t0) * 1000, 1)
                return {"tool": name, "args": args, "status": "ok", "duration_ms": dur, "error": None}, str(out)
            except Exception as exc:
                dur = round((time.perf_counter() - t0) * 1000, 1)
                return {"tool": name, "args": args, "status": "error", "duration_ms": dur, "error": str(exc)}, f"Tool '{name}' failed: {exc}"

        # Execute multiple tool calls in parallel when independent, with per-tool timeout
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(tool_calls)))) as pool:
            futures = [(tc, pool.submit(_invoke_one, tc)) for tc in tool_calls]
            for tc, fut in futures:
                try:
                    log_entry, output_str = fut.result(timeout=settings.tool_timeout_seconds)
                except FuturesTimeoutError:
                    log_entry = {
                        "tool": tc.get("name", ""),
                        "args": tc.get("args", {}),
                        "status": "timeout",
                        "duration_ms": settings.tool_timeout_seconds * 1000.0,
                        "error": "Timed out",
                    }
                    output_str = f"Tool '{tc.get('name')}' timed out after {settings.tool_timeout_seconds}s."
                    errors.append(output_str)
                logs.append(log_entry)
                if log_entry["status"] == "error":
                    errors.append(log_entry["error"] or "Tool error")
                tool_messages.append(
                    ToolMessage(
                        content=output_str,
                        tool_call_id=tc.get("id", f"call_{len(logs)}"),
                    )
                )

        return {
            "messages": tool_messages,
            "tool_calls_log": logs,
            "errors": errors,
            "financial_data": dict(shared_ctx.get("financial_data", {})),
            "calculated_metrics": dict(shared_ctx.get("calculated_metrics", {})),
            "document_evidence": list(shared_ctx.get("document_evidence", [])),
            "news_evidence": list(shared_ctx.get("news_evidence", [])),
            "source_references": list(shared_ctx.get("source_references", {}).values()),
        }

    def verify_node(state: FinSightState) -> Dict[str, Any]:
        ver_update = run_verification_node(state)
        ver_status = ver_update["verification_status"]
        updates: Dict[str, Any] = dict(ver_update)
        if ver_status.get("needs_retry") and ver_status.get("retry_guidance"):
            updates["messages"] = [
                HumanMessage(
                    content=(
                        "[MANDATORY VERIFICATION RETRY GUIDANCE]: "
                        f"{ver_status['retry_guidance']} "
                        "Execute ONLY the missing tool call(s) now, then stop."
                    )
                )
            ]
        return updates

    def generate_response_node(state: FinSightState) -> Dict[str, Any]:
        intent = state.get("analysis_intent", "")
        ver_status = state.get("verification_status", {}) or {}
        fin_data = state.get("financial_data", {}) or {}
        calc_metrics = state.get("calculated_metrics", {}) or {}
        doc_ev = state.get("document_evidence", []) or []
        news_ev = state.get("news_evidence", []) or []
        source_refs = state.get("source_references", []) or []

        # Fast direct-answer path for conceptual/general finance queries (no tools, no financial audit)
        if intent == "general_concept" and not (fin_data or calc_metrics or doc_ev or news_ev):
            llm = _get_llm()
            response = invoke_with_backoff(
                llm,
                [
                    SystemMessage(content=CONCEPTUAL_SYSTEM_PROMPT),
                    HumanMessage(content=state.get("user_query", "")),
                ],
            )
            final_text = _message_text(response)
            tok = extract_token_usage(response)
            ver_status = {
                "status": "not_applicable",
                "passed": True,
                "needs_retry": False,
                "checks": [
                    {
                        "check": "intent_scope",
                        "passed": True,
                        "detail": "General conceptual query; external financial verification not applicable.",
                    }
                ],
                "unresolved_flags": [],
                "checked_sources_count": 0,
                "checked_news_count": 0,
                "post_synthesis_audit": {
                    "citations_verified": True,
                    "unmatched_urls": [],
                    "numbers_verified": True,
                    "unmatched_numbers": [],
                    "audit_status": "not_applicable",
                },
            }
            return {
                "final_response": final_text,
                "verification_status": ver_status,
                "structured_report": {
                    "user_query": state.get("user_query", ""),
                    "identified_companies": [],
                    "analysis_intent": intent,
                    "analysis_markdown": final_text,
                    "verification_status": ver_status,
                    "source_references": [],
                    "tool_calls_log": [],
                    "retry_count": 0,
                },
                "token_usage": {
                    "input_tokens": tok["input_tokens"],
                    "output_tokens": tok["output_tokens"],
                    "estimated_cost_usd": estimate_cost_usd(tok["input_tokens"], tok["output_tokens"]),
                    "model": settings.gemini_model,
                },
            }

        # Build compact grounded payload for final synthesis LLM
        compact_fin = {}
        for tk, cdata in fin_data.items():
            if cdata.get("valid"):
                compact_fin[tk] = {
                    "profile": cdata.get("profile", {}),
                    "currency": cdata.get("currency"),
                    "reporting_periods": cdata.get("reporting_periods"),
                    "statements_by_period": cdata.get("statements_by_period"),
                    "missing_fields": cdata.get("missing_fields"),
                }
            else:
                compact_fin[tk] = {"valid": False, "error": cdata.get("error")}

        compact_calc = {
            "comparison_table": calc_metrics.get("comparison_table", []),
            "compatibility_warnings": calc_metrics.get("compatibility_warnings", []),
            "companies": {
                tk: {
                    "latest_period": c.get("latest_period"),
                    "metrics_by_period": c.get("metrics_by_period"),
                    "trends": c.get("trends"),
                    "risk_indicators": c.get("risk_indicators"),
                }
                for tk, c in (calc_metrics.get("companies", {}) or {}).items()
                if c.get("valid")
            },
        }

        synthesis_payload = {
            "user_query": state.get("user_query", ""),
            "analysis_intent": state.get("analysis_intent", ""),
            "verification_status": ver_status,
            "financial_data": compact_fin,
            "calculated_metrics": compact_calc,
            "document_evidence": [
                {
                    "chunk_id": d["chunk_id"],
                    "ticker": d.get("ticker", ""),
                    "document_name": d["document_name"],
                    "pdf_page_number": d["pdf_page_number"],
                    "source_url": d["source_url"],
                    "similarity_score": d["similarity_score"],
                    "text": d["text"][:800] if state.get("scope_mode") == "selected" else d["text"][:600],
                }
                for d in _balance_document_evidence(doc_ev, limit=10)
            ],
            "news_evidence": [
                {
                    "source_index": n.get("source_index"),
                    "title": n["title"],
                    "source_name": n["source_name"],
                    "published_at": n["published_at"],
                    "source_url": n["source_url"],
                    "content_status": n.get("content_status"),
                    "extraction_limitation": n.get("extraction_limitation"),
                    "evidence_type": n["evidence_type"],
                    "snippet": n["snippet"][:1800] if state.get("scope_mode") == "selected" else n["snippet"][:400],
                }
                for n in news_ev[:10]
            ],
            "source_references": source_refs,
        }

        llm = _get_llm()
        synth_msgs = [
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(
                content="Synthesize a grounded financial research response from this verified state:\n\n"
                + json.dumps(synthesis_payload, default=str)
            ),
        ]
        response = invoke_with_backoff(llm, synth_msgs)
        final_text = _sanitize_markdown_output(_message_text(response))
        tok = extract_token_usage(response)

        # Post-synthesis audit against verified tool outputs & source_references
        post_audit = audit_final_response(final_text, state)
        correction_attempted = False
        correction_resolved = False
        if not post_audit["citations_verified"] or not post_audit["numbers_verified"]:
            correction_attempted = True
            corr_msgs = [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "CORRECTION REQUIRED: Your draft response contained unverified URLs or numerical figures "
                        f"(unmatched_urls={post_audit['unmatched_urls']}, unmatched_numbers={post_audit['unmatched_numbers']}).\n"
                        "Rewrite the response using ONLY exact numbers and verbatim URLs present in the verified state below. "
                        "If a figure cannot be grounded directly in the verified state, OMIT that figure and explicitly state the limitation.\n\n"
                        f"Draft response:\n{final_text}\n\n"
                        f"Verified state:\n{json.dumps(synthesis_payload, default=str)}"
                    )
                ),
            ]
            corr_resp = invoke_with_backoff(llm, corr_msgs)
            final_text = _sanitize_markdown_output(_message_text(corr_resp))
            c_tok = extract_token_usage(corr_resp)
            tok["input_tokens"] += c_tok["input_tokens"]
            tok["output_tokens"] += c_tok["output_tokens"]
            post_audit = audit_final_response(final_text, state)
            correction_resolved = post_audit["citations_verified"] and post_audit["numbers_verified"]

        ver_status = dict(ver_status)
        post_audit["correction_attempted"] = correction_attempted
        post_audit["correction_resolved"] = correction_resolved
        ver_status["post_synthesis_audit"] = post_audit
        notice_lines: List[str] = []
        if not post_audit["citations_verified"]:
            ver_status["passed"] = False
            ver_status.setdefault("unresolved_flags", []).append(
                f"Post-synthesis citation audit flagged unmatched URL(s): {post_audit['unmatched_urls']}"
            )
            notice_lines.append(
                f"- **Citation Notice:** The following URL(s) did not match verified `source_references`: {', '.join(post_audit['unmatched_urls'])}"
            )
        if not post_audit["numbers_verified"]:
            ver_status.setdefault("unresolved_flags", []).append(
                f"Post-synthesis numerical audit flagged unverified figure(s): {post_audit['unmatched_numbers']}"
            )
            notice_lines.append(
                f"- **Numerical Verification Notice:** After bounded correction, the following figure(s) could not be matched directly to verified tool outputs and should be treated as unverified: {', '.join(post_audit['unmatched_numbers'])}"
            )
        if notice_lines:
            final_text = final_text.rstrip() + "\n\n---\n**Automated Post-Synthesis Verification Notices:**\n" + "\n".join(notice_lines)

        prev_usage = dict(state.get("token_usage", {}) or {})
        in_total = int(prev_usage.get("input_tokens", 0)) + tok["input_tokens"]
        out_total = int(prev_usage.get("output_tokens", 0)) + tok["output_tokens"]

        structured_report = {
            "user_query": state.get("user_query", ""),
            "identified_companies": state.get("identified_companies", []),
            "analysis_intent": state.get("analysis_intent", ""),
            "analysis_markdown": final_text,
            "financial_data": fin_data,
            "calculated_metrics": calc_metrics,
            "document_evidence": doc_ev,
            "news_evidence": news_ev,
            "source_references": source_refs,
            "verification_status": ver_status,
            "tool_calls_log": state.get("tool_calls_log", []),
            "retry_count": state.get("retry_count", 0),
        }

        return {
            "final_response": final_text,
            "verification_status": ver_status,
            "structured_report": structured_report,
            "token_usage": {
                "input_tokens": in_total,
                "output_tokens": out_total,
                "estimated_cost_usd": estimate_cost_usd(in_total, out_total),
                "model": settings.gemini_model,
            },
        }

    def route_after_parse(state: FinSightState) -> str:
        if (
            state.get("analysis_intent") == "general_concept"
            and not state.get("identified_companies")
            and not state.get("uploaded_only")
            and state.get("scope_mode", "all") != "selected"
        ):
            return "generate_response"
        return "agent_reason"

    def route_after_agent(state: FinSightState) -> str:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        iteration = int(state.get("iteration_count", 0))
        if tool_calls and iteration < settings.max_agent_iterations:
            return "execute_tools"
        return "verify"

    def route_after_verify(state: FinSightState) -> str:
        ver_status = state.get("verification_status", {}) or {}
        if ver_status.get("needs_retry"):
            return "agent_reason"
        return "generate_response"

    graph = StateGraph(FinSightState)
    graph.add_node("parse_context", parse_context_node)
    graph.add_node("agent_reason", agent_reason_node)
    graph.add_node("execute_tools", execute_tools_node)
    graph.add_node("verify", verify_node)
    graph.add_node("generate_response", generate_response_node)

    graph.add_edge(START, "parse_context")
    graph.add_conditional_edges(
        "parse_context",
        route_after_parse,
        {"generate_response": "generate_response", "agent_reason": "agent_reason"},
    )
    graph.add_conditional_edges(
        "agent_reason",
        route_after_agent,
        {"execute_tools": "execute_tools", "verify": "verify"},
    )
    graph.add_edge("execute_tools", "agent_reason")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"agent_reason": "agent_reason", "generate_response": "generate_response"},
    )
    graph.add_edge("generate_response", END)

    return graph.compile()


def run_finsight_query(
    user_query: str,
    session_id: str = "default",
    conversation_history: Optional[List[Dict[str, str]]] = None,
    prior_tickers: Optional[List[str]] = None,
    uploaded_docs: Optional[List[Dict[str, Any]]] = None,
    scope_mode: str = "all",
    selected_sources: Optional[List[Dict[str, Any]]] = None,
    llm_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Execute one end-to-end FinSight LangGraph turn."""
    t0 = time.perf_counter()
    shared_ctx: Dict[str, Any] = {}
    app = build_finsight_graph(shared_ctx=shared_ctx, llm_factory=llm_factory)
    initial_state: FinSightState = {
        "session_id": session_id,
        "user_query": user_query,
        "conversation_history": conversation_history or [],
        "identified_companies": prior_tickers or [],
        "uploaded_docs": uploaded_docs or [],
        "scope_mode": scope_mode or "all",
        "selected_sources": selected_sources or [],
        "selected_source_ids": [s.get("id", "") for s in (selected_sources or []) if s.get("id")],
    }
    final_state = app.invoke(initial_state)
    final_state["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return final_state
