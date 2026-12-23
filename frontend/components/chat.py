"""Financial Research Chat, Execution Trace, Citations, and Report Export UI."""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st

from frontend.components.charts import build_comparison_chart


SAMPLE_PROMPTS = [
    "Compare Apple and Microsoft based on profitability, liquidity and debt risk over the past three years.",
    "Calculate NVIDIA's revenue growth, operating margin, and free cash flow.",
    "What supply chain and geopolitical risks does Apple disclose in its Form 10-K?",
    "What recent developments and news affect Amazon and Microsoft AI investments?",
]


def _render_result_details(res: dict, backend_url: str, key_prefix: str) -> None:
    ver = res.get("verification_status", {}) or {}
    v_status = ver.get("status", "")
    if v_status == "not_applicable":
        st.info(f"Verification: NOT APPLICABLE (General conceptual query) | Duration: {res.get('duration_ms', 0):.0f} ms")
    elif v_status == "insufficient_evidence":
        st.warning(f"Verification: INSUFFICIENT EVIDENCE | Retries: {res.get('retry_count', 0)} | Duration: {res.get('duration_ms', 0):.0f} ms")
    elif ver.get("passed"):
        st.success(f"Verification: PASSED | Retries: {res.get('retry_count', 0)} | Duration: {res.get('duration_ms', 0):.0f} ms")
    else:
        st.warning(f"Verification: PASSED WITH CAVEATS | Retries: {res.get('retry_count', 0)}")
        for flag in ver.get("unresolved_flags", []):
            st.caption(f"• {flag}")

    calc = res.get("calculated_metrics", {}) or {}
    comp_rows = calc.get("comparison_table", [])
    if comp_rows:
        st.markdown("**Verified Comparison Table**")
        display_cols = [c for c in comp_rows[0].keys() if not c.endswith("_raw")]
        st.dataframe(pd.DataFrame(comp_rows)[display_cols], use_container_width=True, hide_index=True)
        tickers = [t for t in res.get("identified_companies", []) if t in (calc.get("companies") or {})]
        if len(tickers) >= 2:
            st.plotly_chart(build_comparison_chart(comp_rows, tickers), use_container_width=True, key=f"{key_prefix}_cmp_chart")

    with st.expander("Agent Execution Trace", expanded=False):
        logs = res.get("tool_calls_log", [])
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        else:
            st.caption("No tools invoked for this query.")
        if ver.get("checks"):
            st.markdown("**Verification Checks**")
            st.dataframe(pd.DataFrame(ver["checks"]), use_container_width=True, hide_index=True)
        tok = res.get("token_usage", {})
        if tok:
            st.caption(
                f"Model: `{tok.get('model')}` | Input tokens: {tok.get('input_tokens', 0):,} | "
                f"Output tokens: {tok.get('output_tokens', 0):,} | "
                f"Ref paid-tier estimate: ${tok.get('estimated_cost_usd', 0.0):.5f} ($0 on free tier)"
            )

    with st.expander(f"Source Citations ({len(res.get('source_references', []))})", expanded=False):
        refs = res.get("source_references", [])
        if not refs:
            st.caption("No external sources cited.")
        for idx, ref in enumerate(refs, start=1):
            st.markdown(
                f"{idx}. **{ref.get('title', 'Source')}** (`{ref.get('type', '')}`, {ref.get('period', '')}) — {ref.get('source_url', '')}"
            )

    if res.get("structured_report"):
        c1, c2 = st.columns(2)
        payload = {"title": f"FinSight Report — {', '.join(res.get('identified_companies', [])) or 'Research'}", "structured_report": res["structured_report"]}
        with c1:
            if st.button("Prepare Markdown Report", key=f"{key_prefix}_md_btn"):
                r = httpx.post(f"{backend_url}/reports/export/markdown", json=payload, timeout=20.0)
                if r.status_code == 200:
                    st.download_button("Download .md", data=r.content, file_name="finsight_report.md", mime="text/markdown", key=f"{key_prefix}_md_dl")
        with c2:
            if st.button("Prepare PDF Report", key=f"{key_prefix}_pdf_btn"):
                r = httpx.post(f"{backend_url}/reports/export/pdf", json=payload, timeout=25.0)
                if r.status_code == 200:
                    st.download_button("Download .pdf", data=r.content, file_name="finsight_report.pdf", mime="application/pdf", key=f"{key_prefix}_pdf_dl")


def render_research_chat(backend_url: str, gemini_configured: bool) -> None:
    st.subheader("Agentic Financial Research Chat")
    if not gemini_configured:
        st.info(
            "GEMINI_API_KEY is not set in your local `.env` yet. Add a free-tier Google AI Studio key and restart the backend to run live agent queries. "
            "Meanwhile, the Company Overview dashboard, PDF upload, News URL ingestion, and Dataset Manifest work without an API key."
        )

    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = None

    uploaded_docs = st.session_state.get("uploaded_docs", [])
    if uploaded_docs:
        doc_labels = {d["doc_id"]: f"{d['filename']} ({d.get('ticker') or 'General'})" for d in uploaded_docs if d.get("doc_id")}
        selected_ids = st.multiselect(
            "Session Uploaded PDFs (available for document Q&A)",
            options=list(doc_labels.keys()),
            default=st.session_state.get("selected_uploaded_doc_ids", list(doc_labels.keys())),
            format_func=lambda k: doc_labels[k],
            key="selected_uploaded_doc_ids",
        )
    else:
        selected_ids = []

    cols = st.columns(len(SAMPLE_PROMPTS))
    selected_sample = None
    for i, sp in enumerate(SAMPLE_PROMPTS):
        if cols[i].button(sp[:42] + "...", key=f"sample_{i}", help=sp):
            selected_sample = sp

    for idx, turn in enumerate(st.session_state["chat_turns"]):
        with st.chat_message("user"):
            st.markdown(turn["query"])
        with st.chat_message("assistant"):
            st.markdown(turn["result"].get("final_response", ""))
            _render_result_details(turn["result"], backend_url, key_prefix=f"turn_{idx}")

    user_input = st.chat_input("Ask FinSight to analyse companies, compare ratios, check 10-K risks, or research news...")
    query = selected_sample or user_input
    if query:
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph agent, tools, and mandatory verification..."):
                try:
                    resp = httpx.post(
                        f"{backend_url}/query",
                        json={
                            "query": query,
                            "session_id": st.session_state.get("session_id"),
                            "uploaded_doc_ids": selected_ids or None,
                        },
                        timeout=95.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["session_id"] = data.get("session_id")
                        st.session_state["chat_turns"].append({"query": query, "result": data})
                        st.markdown(data.get("final_response", ""))
                        _render_result_details(data, backend_url, key_prefix=f"turn_{len(st.session_state['chat_turns'])}")
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"Query failed ({resp.status_code}): {detail}")
                except Exception as exc:
                    st.error(f"Request error: {exc}")
