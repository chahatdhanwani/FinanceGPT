"""Sources management page: My sources (persistent user-added PDFs & articles) and Preloaded KB."""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st


def render_sources_page(backend_url: str) -> None:
    st.markdown("### Sources")
    st.caption("Manage your uploaded PDFs and ingested news articles, or browse the preloaded knowledge base.")

    try:
        resp = httpx.get(f"{backend_url}/sources", timeout=10.0)
        if resp.status_code != 200:
            st.error(f"Could not load sources ({resp.status_code}).")
            return
        payload = resp.json()
    except Exception as exc:
        st.error(f"Backend connection error: {exc}")
        return

    my_sources = payload.get("my_sources", [])
    preloaded_kb = payload.get("preloaded_kb", [])

    st.markdown("#### My sources")
    if not my_sources:
        st.info("No user-added PDFs or news articles yet. Use the left sidebar to add news URLs or upload PDFs.")
    else:
        selected_ids = list(st.session_state.get("selected_source_ids", []))
        sel_set = set(selected_ids)

        for src in my_sources:
            sid = src.get("id", "")
            title = src.get("title") or sid
            doc_type = src.get("doc_type", "")
            is_pdf = doc_type == "uploaded_pdf"
            type_label = "PDF Document" if is_pdf else "News Article"
            ing_status = src.get("ingestion_status", "ingested")
            if not is_pdf:
                depth_label = "Full text" if ing_status == "full_text" else "Metadata only"
                status_text = f"{depth_label} ({ing_status})"
            else:
                status_text = f"Indexed ({ing_status})"

            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([4, 2, 1.5, 1])
                with c1:
                    st.markdown(f"**{title}**")
                    url = src.get("source_url", "")
                    if url and not url.startswith("local_upload://"):
                        st.caption(f"URL: {url}")
                    elif src.get("ticker"):
                        st.caption(f"Ticker: {src.get('ticker')} | Period: {src.get('reporting_period_or_date', 'unknown')}")
                with c2:
                    st.caption(f"Type: {type_label}")
                    st.caption(f"Status: {status_text}")
                with c3:
                    checked = st.checkbox(
                        "Use in research",
                        value=(sid in sel_set),
                        key=f"src_sel_{sid}",
                    )
                    if checked and sid not in sel_set:
                        sel_set.add(sid)
                        st.session_state["selected_source_ids"] = list(sel_set)
                    elif not checked and sid in sel_set:
                        sel_set.discard(sid)
                        st.session_state["selected_source_ids"] = list(sel_set)
                with c4:
                    if st.button("Remove", key=f"src_del_{sid}", use_container_width=True):
                        del_resp = httpx.delete(f"{backend_url}/sources/{sid}", timeout=10.0)
                        if del_resp.status_code == 200:
                            sel_set.discard(sid)
                            st.session_state["selected_source_ids"] = list(sel_set)
                            st.rerun()
                        else:
                            st.error("Failed to remove source.")

    st.divider()
    st.markdown(f"#### Preloaded knowledge base ({len(preloaded_kb)} entries)")
    if preloaded_kb:
        df = pd.DataFrame(preloaded_kb)
        filter_q = st.text_input("Filter preloaded filings and articles by ticker, company, or title", key="kb_filter").strip().lower()
        if filter_q:
            mask = df.apply(lambda r: filter_q in str(r.get("ticker", "")).lower() or filter_q in str(r.get("company_name", "")).lower() or filter_q in str(r.get("title", "")).lower(), axis=1)
            df = df[mask]
        cols = [c for c in ["ticker", "company_name", "doc_type", "reporting_period_or_date", "ingestion_status", "title", "source_url"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
    else:
        st.caption("No preloaded entries found.")
