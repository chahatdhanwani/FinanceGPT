"""Main Streamlit application for FinSight."""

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
from frontend.components.ingestion import render_ingestion_panel

st.set_page_config(
    page_title="FinSight — Agentic Financial Research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean fintech styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #0F172A; font-weight: 700; }
    [data-testid="stMetricValue"] { font-size: 1.35rem; color: #1E3A8A; }
    </style>
    """,
    unsafe_allow_html=True,
)

BACKEND_URL = os.getenv("BACKEND_URL", settings.backend_url)

with st.sidebar:
    st.title("📊 FinSight")
    st.caption("Agentic Financial Research & Analysis Platform")

    page = st.radio(
        "Navigation",
        options=["Research Chat", "Company Overview", "Data & Ingestion"],
        index=0,
    )

    st.divider()
    health_data = None
    try:
        r = httpx.get(f"{BACKEND_URL}/health", timeout=4.0)
        if r.status_code == 200:
            health_data = r.json()
    except Exception:
        health_data = None

    if health_data:
        st.success("Backend: Connected")
        st.caption(f"Model: `{health_data.get('gemini_model')}`")
        st.caption(f"Gemini Key: {'Configured' if health_data.get('gemini_configured') else 'Not Set'}")
        st.caption(f"Indexed Chunks: {health_data.get('indexed_chunks', 0):,}")
    else:
        st.error("Backend: Disconnected")
        st.caption(f"Expected at `{BACKEND_URL}`")

    if st.button("New Research Session", use_container_width=True):
        st.session_state["chat_turns"] = []
        st.session_state["session_id"] = None
        st.rerun()

st.title("FinSight Financial Research Desk")

if page == "Research Chat":
    render_research_chat(
        backend_url=BACKEND_URL,
        gemini_configured=bool(health_data and health_data.get("gemini_configured")),
    )
elif page == "Company Overview":
    render_company_dashboard(backend_url=BACKEND_URL)
else:
    render_ingestion_panel(backend_url=BACKEND_URL)
