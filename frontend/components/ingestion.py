"""PDF Upload, News URL Ingestion, and Dataset Manifest Viewer."""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st


def render_ingestion_panel(backend_url: str) -> None:
    st.subheader("Data Ingestion & Dataset Manifest")
    col_pdf, col_news = st.columns(2)

    with col_pdf:
        st.markdown("#### Upload Financial PDF (10-K / Annual Report)")
        with st.form("pdf_upload_form"):
            up_file = st.file_uploader("Choose PDF file", type=["pdf"])
            up_ticker = st.text_input("Company Ticker (optional)", placeholder="AAPL").strip().upper()
            up_company = st.text_input("Company Name (optional)", placeholder="Apple Inc.")
            up_period = st.text_input("Reporting Period", value="2026-09-30")
            submit_pdf = st.form_submit_button("Upload & Index PDF", type="primary")
        if submit_pdf:
            if not up_file:
                st.warning("Please select a PDF file first.")
            else:
                with st.spinner("Extracting, chunking, and indexing PDF into FAISS..."):
                    files = {"file": (up_file.name, up_file.getvalue(), "application/pdf")}
                    data = {"ticker": up_ticker, "company_name": up_company, "reporting_period": up_period}
                    resp = httpx.post(f"{backend_url}/ingest/pdf", files=files, data=data, timeout=60.0)
                    if resp.status_code == 200:
                        res = resp.json()
                        st.success(f"Indexed `{res['filename']}` ({res.get('chunks_added', 0)} chunks; total index: {res.get('total_chunks', 0)}).")
                        up_list = st.session_state.setdefault("uploaded_docs", [])
                        if not any(d.get("doc_id") == res.get("doc_id") for d in up_list):
                            up_list.append(
                                {
                                    "doc_id": res.get("doc_id"),
                                    "filename": res.get("filename"),
                                    "ticker": up_ticker,
                                    "company_name": up_company,
                                }
                            )
                        sel_ids = st.session_state.setdefault("selected_uploaded_doc_ids", [])
                        if res.get("doc_id") and res["doc_id"] not in sel_ids:
                            sel_ids.append(res["doc_id"])
                    else:
                        st.error(resp.json().get("detail", "PDF upload failed."))

    with col_news:
        st.markdown("#### Ingest Public Financial News URL")
        with st.form("news_ingest_form"):
            news_url = st.text_input("Article URL (https://...)", placeholder="https://finance.yahoo.com/...")
            news_ticker = st.text_input("Related Ticker", placeholder="NVDA").strip().upper()
            submit_news = st.form_submit_button("Fetch & Store Article", type="primary")
        if submit_news:
            if not news_url:
                st.warning("Please enter an article URL.")
            else:
                with st.spinner("Validating URL and extracting article..."):
                    resp = httpx.post(
                        f"{backend_url}/ingest/news",
                        json={"url": news_url, "ticker": news_ticker or None},
                        timeout=25.0,
                    )
                    if resp.status_code == 200:
                        art = resp.json().get("article", {})
                        st.success(f"Stored: {art.get('title', news_url)} ({art.get('content_status')})")
                    else:
                        st.error(resp.json().get("detail", "Article ingestion failed."))

    st.markdown("#### Dataset Manifest (`data/dataset_manifest.json`)")
    try:
        m_resp = httpx.get(f"{backend_url}/manifest", timeout=10.0)
        if m_resp.status_code == 200:
            entries = m_resp.json().get("entries", [])
            if entries:
                df = pd.DataFrame(entries)
                cols = [c for c in ["ticker", "company_name", "doc_type", "reporting_period_or_date", "ingestion_status", "data_origin", "title", "source_url"] if c in df.columns]
                st.dataframe(df[cols], use_container_width=True, hide_index=True)
            else:
                st.info("Manifest is currently empty.")
    except Exception as exc:
        st.error(f"Could not load manifest: {exc}")
