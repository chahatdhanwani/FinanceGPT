"""Main Streamlit application for FinSight — clean institutional research workspace."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import streamlit as st

from config import settings
from frontend.components.chat import render_research_chat
from frontend.components.dashboard import render_company_dashboard
from frontend.components.sources import render_sources_page

st.set_page_config(
    page_title="FinanceGPT — Agentic Financial Research & Analysis Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean institutional white / light-grey / dark-navy styling; hide Streamlit chrome
st.markdown(
    """
    <style>
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDeployButton"], .stDeployButton {
        visibility: hidden;
        display: none;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
        max-width: 1120px;
    }
    section[data-testid="stSidebar"] {
        background-color: #F5F6F8;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0.75rem;
        padding-bottom: 1rem;
    }
    section[data-testid="stSidebar"] hr {
        margin: 0.45rem 0;
    }
    h1, h2, h3, h4 {
        color: #0F172A;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.18rem;
        color: #0F172A;
        font-weight: 600;
    }
    .finsight-brand {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .finsight-sub {
        font-size: 0.76rem;
        color: #475569;
        margin-bottom: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BACKEND_URL = os.getenv("BACKEND_URL", settings.backend_url)

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Research"
if "selected_source_ids" not in st.session_state:
    st.session_state["selected_source_ids"] = []

health_data = None
try:
    r = httpx.get(f"{BACKEND_URL}/health", timeout=4.0)
    if r.status_code == 200:
        health_data = r.json()
except Exception:
    health_data = None

with st.sidebar:
    # 1. FinanceGPT branding
    st.markdown('<div class="finsight-brand">FinanceGPT</div>', unsafe_allow_html=True)
    st.markdown('<div class="finsight-sub">Agentic Financial Research &amp; Analysis Platform</div>', unsafe_allow_html=True)

    # 2. New chat button
    if st.button("New chat", use_container_width=True, type="primary"):
        st.session_state["chat_turns"] = []
        st.session_state["session_id"] = None
        st.session_state["nav_page"] = "Research"
        st.rerun()

    st.divider()

    # 3. Clean highlighted navigation menu items (no radio buttons)
    for nav_label in ("Research", "Companies", "Sources"):
        is_active = st.session_state.get("nav_page", "Research") == nav_label
        if st.button(
            nav_label,
            key=f"nav_{nav_label}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["nav_page"] = nav_label
            st.rerun()

    st.divider()

    # 4. Add news articles (multiline URLs; ticker moved to Advanced options)
    st.markdown("**Add news articles**")
    urls_text = st.text_area(
        "Article URLs (one per line)",
        placeholder="https://example.com/article-1\nhttps://example.com/article-2",
        height=76,
        key="sidebar_news_urls",
        label_visibility="collapsed",
    )
    with st.expander("Advanced options", expanded=False):
        news_ticker = st.text_input("Ticker (optional)", placeholder="e.g., AAPL", key="sidebar_news_ticker").strip().upper()
    if st.button("Process URLs", use_container_width=True):
        url_lines = [u.strip() for u in (urls_text or "").splitlines() if u.strip()]
        if not url_lines:
            st.warning("Enter at least one URL.")
        else:
            sel_ids = list(st.session_state.get("selected_source_ids", []))
            for idx, u in enumerate(url_lines, start=1):
                with st.spinner(f"Processing {idx}/{len(url_lines)}..."):
                    try:
                        resp = httpx.post(
                            f"{BACKEND_URL}/ingest/news",
                            json={"url": u, "ticker": news_ticker or None},
                            timeout=25.0,
                        )
                        if resp.status_code == 200:
                            payload = resp.json()
                            art = payload.get("article", {})
                            aid = art.get("id")
                            if aid and aid not in sel_ids:
                                sel_ids.append(aid)
                            if payload.get("status") == "duplicate" or payload.get("reused"):
                                st.info(f"Duplicate reused: {art.get('title', u)}")
                            else:
                                st.success(f"Ingested ({art.get('content_status', 'ok')}): {art.get('title', u)}")
                        else:
                            detail = resp.json().get("detail", resp.text)
                            st.error(f"Failed ({u}): {detail}")
                    except Exception as exc:
                        st.error(f"Failed ({u}): {exc}")
            st.session_state["selected_source_ids"] = sel_ids

    st.divider()

    # 5. PDF uploader supporting multiple files
    st.markdown("**Upload PDFs**")
    up_files = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True, key="sidebar_pdf_files", label_visibility="collapsed")
    with st.expander("PDF options", expanded=False):
        pdf_ticker = st.text_input("PDF Ticker (optional)", placeholder="e.g., NFLX", key="sidebar_pdf_ticker").strip().upper()
    if st.button("Upload PDFs", use_container_width=True):
        if not up_files:
            st.warning("Select one or more PDF files first.")
        else:
            sel_ids = list(st.session_state.get("selected_source_ids", []))
            for idx, fobj in enumerate(up_files, start=1):
                with st.spinner(f"Indexing {fobj.name} ({idx}/{len(up_files)})..."):
                    try:
                        files = {"file": (fobj.name, fobj.getvalue(), "application/pdf")}
                        data = {"ticker": pdf_ticker, "company_name": "", "reporting_period": "unknown"}
                        resp = httpx.post(f"{BACKEND_URL}/ingest/pdf", files=files, data=data, timeout=60.0)
                        if resp.status_code == 200:
                            res = resp.json()
                            doc_id = res.get("doc_id")
                            if doc_id and doc_id not in sel_ids:
                                sel_ids.append(doc_id)
                            if res.get("reused_existing") or res.get("status") == "already_indexed":
                                st.info(
                                    f"Duplicate reused: {res['filename']} "
                                    f"(already indexed; total: {res.get('total_chunks', 0):,} chunks)."
                                )
                            else:
                                st.success(
                                    f"Indexed {res['filename']} ({res.get('chunks_added', 0)} chunks; "
                                    f"total: {res.get('total_chunks', 0):,})."
                                )
                        else:
                            st.error(f"Failed ({fobj.name}): {resp.json().get('detail', 'Upload failed')}")
                    except Exception as exc:
                        st.error(f"Failed ({fobj.name}): {exc}")
            st.session_state["selected_source_ids"] = sel_ids

    st.divider()

    # 6. Recent chat history
    st.markdown("**Recent chat history**")
    try:
        s_resp = httpx.get(f"{BACKEND_URL}/sessions", timeout=4.0)
        sessions = s_resp.json().get("sessions", []) if s_resp.status_code == 200 else []
    except Exception:
        sessions = []

    if not sessions:
        st.caption("No recent conversations.")
    else:
        for sess in sessions[:6]:
            sid = sess.get("session_id")
            label = (sess.get("title") or "Untitled")[:34]
            if st.button(label, key=f"hist_{sid}", use_container_width=True):
                try:
                    m_resp = httpx.get(f"{BACKEND_URL}/sessions/{sid}/messages", timeout=5.0)
                    if m_resp.status_code == 200:
                        msgs = m_resp.json().get("messages", [])
                        turns = []
                        cur_q = None
                        for m in msgs:
                            if m.get("role") == "user":
                                cur_q = m.get("content", "")
                            elif m.get("role") == "assistant" and cur_q is not None:
                                turns.append({"query": cur_q, "text": m.get("content", "")})
                                cur_q = None
                        st.session_state["session_id"] = sid
                        st.session_state["chat_turns"] = turns
                        st.session_state["nav_page"] = "Research"
                        st.rerun()
                except Exception:
                    pass

page = st.session_state.get("nav_page", "Research")
if page == "Research":
    with st.container(key="page_research"):
        render_research_chat(
            backend_url=BACKEND_URL,
            gemini_configured=bool(health_data and health_data.get("gemini_configured")),
        )
elif page == "Companies":
    with st.container(key="page_companies"):
        render_company_dashboard(backend_url=BACKEND_URL)
else:
    with st.container(key="page_sources"):
        render_sources_page(backend_url=BACKEND_URL)
