"""Clean ChatGPT-style Research page with scoped source selection and collapsed details."""

from __future__ import annotations

import re
from typing import Any, Dict, List

import httpx
import pandas as pd
import streamlit as st

from frontend.components.charts import build_comparison_chart


EXAMPLE_QUERIES = [
    "Compare Apple and Microsoft in terms of profitability in 5 lines.",
    "Calculate Tesla's debt-to-equity ratio and show the calculation.",
    "What are the top three business risks mentioned in NVIDIA's latest annual report?",
    "Compare Apple and Microsoft based on financial performance, annual report risks and recent news.",
]


def _escape_streamlit_dollars(text: str) -> str:
    """Escape `$` before digits so Streamlit Markdown never triggers unintended KaTeX math mode."""
    return re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text or "")


def _fetch_my_sources(backend_url: str) -> List[Dict[str, Any]]:
    try:
        r = httpx.get(f"{backend_url}/sources", timeout=6.0)
        if r.status_code == 200:
            return r.json().get("my_sources", [])
    except Exception:
        pass
    return []


def _render_result_details(res: dict, backend_url: str, key_prefix: str) -> None:
    calc = res.get("calculated_metrics", {}) or {}
    comp_rows = calc.get("comparison_table", [])
    if comp_rows:
        display_cols = [c for c in comp_rows[0].keys() if not c.endswith("_raw")]
        st.dataframe(pd.DataFrame(comp_rows)[display_cols], use_container_width=True, hide_index=True)
        tickers = [t for t in res.get("identified_companies", []) if t in (calc.get("companies") or {})]
        if len(tickers) >= 2:
            st.plotly_chart(build_comparison_chart(comp_rows, tickers), use_container_width=True, key=f"{key_prefix}_cmp_chart")

    refs = res.get("source_references", [])
    with st.expander(f"Sources & Citations ({len(refs)})", expanded=False):
        if not refs:
            st.caption("No external sources cited.")
        for idx, ref in enumerate(refs, start=1):
            url = ref.get("source_url", "")
            title = ref.get("title", "Source")
            rtype = ref.get("type", "")
            period = ref.get("period", "")
            if url and not url.startswith("local_upload://"):
                st.markdown(f"{idx}. **{title}** ({rtype}, {period}) — [{url}]({url})")
            else:
                st.markdown(f"{idx}. **{title}** ({rtype}, {period}) — Uploaded PDF")

    ver = res.get("verification_status", {}) or {}
    v_status = ver.get("status", "")
    with st.expander(f"Verification Details ({v_status or ('passed' if ver.get('passed') else 'caveats')})", expanded=False):
        if v_status == "not_applicable":
            st.caption("General conceptual query; external financial verification not applicable.")
        elif v_status == "insufficient_evidence":
            st.caption(f"Insufficient evidence found | Retries: {res.get('retry_count', 0)} | Duration: {res.get('duration_ms', 0):.0f} ms")
        elif ver.get("passed"):
            st.caption(f"Passed | Retries: {res.get('retry_count', 0)} | Duration: {res.get('duration_ms', 0):.0f} ms")
        else:
            st.caption(f"Passed with caveats | Retries: {res.get('retry_count', 0)} | Duration: {res.get('duration_ms', 0):.0f} ms")
            for flag in ver.get("unresolved_flags", []):
                st.caption(f"• {flag}")
        if ver.get("checks"):
            st.dataframe(pd.DataFrame(ver["checks"]), use_container_width=True, hide_index=True)

    with st.expander("Tool Execution Trace", expanded=False):
        logs = res.get("tool_calls_log", [])
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        else:
            st.caption("No tools invoked for this query.")
        tok = res.get("token_usage", {})
        if tok:
            st.caption(
                f"Model: {tok.get('model')} | Input tokens: {tok.get('input_tokens', 0):,} | "
                f"Output tokens: {tok.get('output_tokens', 0):,} | Duration: {res.get('duration_ms', 0):.0f} ms"
            )

    if res.get("structured_report"):
        with st.expander("Export Report", expanded=False):
            c1, c2 = st.columns(2)
            payload = {
                "title": f"FinSight Report — {', '.join(res.get('identified_companies', [])) or 'Research'}",
                "structured_report": res["structured_report"],
            }
            with c1:
                if st.button("Prepare Markdown", key=f"{key_prefix}_md_btn"):
                    r = httpx.post(f"{backend_url}/reports/export/markdown", json=payload, timeout=20.0)
                    if r.status_code == 200:
                        st.download_button("Download .md", data=r.content, file_name="finsight_report.md", mime="text/markdown", key=f"{key_prefix}_md_dl")
            with c2:
                if st.button("Prepare PDF", key=f"{key_prefix}_pdf_btn"):
                    r = httpx.post(f"{backend_url}/reports/export/pdf", json=payload, timeout=25.0)
                    if r.status_code == 200:
                        st.download_button("Download .pdf", data=r.content, file_name="finsight_report.pdf", mime="application/pdf", key=f"{key_prefix}_pdf_dl")


def render_research_chat(backend_url: str, gemini_configured: bool) -> None:
    if not gemini_configured:
        st.info("GEMINI_API_KEY is not configured in .env. Add a key and restart the backend to run live queries.")

    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = None
    if "selected_source_ids" not in st.session_state:
        st.session_state["selected_source_ids"] = []

    selected_example = None
    if not st.session_state["chat_turns"]:
        st.markdown('<div style="padding-top: 2.5rem; padding-bottom: 1rem;"></div>', unsafe_allow_html=True)
        st.markdown("### What would you like to research?")
        st.caption("Ask about company financials, ratios, SEC 10-K disclosures, ingested news articles, or uploaded PDFs.")
        c1, c2 = st.columns(2)
        for i, ex in enumerate(EXAMPLE_QUERIES):
            col = c1 if i % 2 == 0 else c2
            if col.button(ex, key=f"ex_q_{i}", use_container_width=True):
                selected_example = ex

    for idx, turn in enumerate(st.session_state["chat_turns"]):
        with st.chat_message("user"):
            st.markdown(turn["query"])
        with st.chat_message("assistant"):
            if turn.get("result"):
                st.markdown(_escape_streamlit_dollars(turn["result"].get("final_response", "")))
                _render_result_details(turn["result"], backend_url, key_prefix=f"turn_{idx}")
            else:
                st.markdown(_escape_streamlit_dollars(turn.get("text", "")))

    # Research scope selector near the bottom chat input
    my_sources = _fetch_my_sources(backend_url)
    source_labels = {
        s["id"]: f"[{'PDF' if s.get('doc_type') == 'uploaded_pdf' else 'Article'}] {s.get('title', s['id'])}"
        for s in my_sources
        if s.get("id")
    }

    with st.container(border=True):
        sc1, sc2 = st.columns([1.4, 2.6])
        with sc1:
            scope_label = st.radio(
                "Research scope",
                options=["All available sources", "Selected sources only"],
                index=1 if st.session_state.get("scope_mode") == "selected" else 0,
                horizontal=True,
                key="scope_mode_radio",
            )
            scope_mode = "selected" if scope_label == "Selected sources only" else "all"
            st.session_state["scope_mode"] = scope_mode
        with sc2:
            if scope_mode == "selected":
                if not source_labels:
                    st.caption("No uploaded PDFs or ingested articles available yet. Add sources in the sidebar or Sources page.")
                    active_selected_ids = []
                else:
                    valid_defaults = [sid for sid in st.session_state.get("selected_source_ids", []) if sid in source_labels]
                    active_selected_ids = st.multiselect(
                        "Select sources for this conversation",
                        options=list(source_labels.keys()),
                        default=valid_defaults,
                        format_func=lambda k: source_labels[k],
                        key="research_selected_sources_ms",
                    )
                    st.session_state["selected_source_ids"] = active_selected_ids
            else:
                active_selected_ids = []
                st.caption("Using all preloaded 10-K filings, curated news, yfinance financials, and your added sources.")

        if scope_mode == "selected" and active_selected_ids:
            st.caption("Active selected sources: " + " | ".join(source_labels[sid] for sid in active_selected_ids))

    user_input = st.chat_input("Ask a financial research question...")
    query = selected_example or user_input
    if query:
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            with st.spinner("Researching and verifying..."):
                try:
                    resp = httpx.post(
                        f"{backend_url}/query",
                        json={
                            "query": query,
                            "session_id": st.session_state.get("session_id"),
                            "scope_mode": st.session_state.get("scope_mode", "all"),
                            "selected_source_ids": st.session_state.get("selected_source_ids") or None,
                        },
                        timeout=95.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["session_id"] = data.get("session_id")
                        st.session_state["chat_turns"].append({"query": query, "result": data})
                        st.markdown(_escape_streamlit_dollars(data.get("final_response", "")))
                        _render_result_details(data, backend_url, key_prefix=f"turn_{len(st.session_state['chat_turns'])}")
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"Query failed ({resp.status_code}): {detail}")
                except Exception as exc:
                    st.error(f"Request error: {exc}")
