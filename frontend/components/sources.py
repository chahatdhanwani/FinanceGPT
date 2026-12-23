"""Compact Sources management page: My sources table/list and Preloaded KB."""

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
        st.info("No user-added PDFs or news articles yet. Use the sidebar to add URLs or upload PDFs.")
    else:
        sel_set = set(st.session_state.get("selected_source_ids", []))
        h1, h2, h3, h4, h5, h6 = st.columns([3.0, 0.9, 1.4, 1.1, 0.8, 0.8])
        h1.markdown("**Title**")
        h2.markdown("**Type**")
        h3.markdown("**Period**")
        h4.markdown("**Status**")
        h5.markdown("**Use**")
        h6.markdown("**Del**")
        st.markdown("<hr style='margin:0.2rem 0 0.4rem 0; border-color:#E2E8F0;'/>", unsafe_allow_html=True)

        for src in my_sources:
            sid = src.get("id", "")
            title = src.get("title") or sid
            doc_type = src.get("doc_type", "")
            is_pdf = doc_type == "uploaded_pdf"
            type_label = "PDF" if is_pdf else "Article"
            period = src.get("reporting_period_or_date") or "Unknown"
            if period == "unknown":
                period = "Unknown"
            ing_status = src.get("ingestion_status", "ingested")
            status_text = "Indexed" if is_pdf else ("Full text" if ing_status == "full_text" else "Metadata only")
            url = src.get("source_url", "")

            c1, c2, c3, c4, c5, c6 = st.columns([3.0, 0.9, 1.4, 1.1, 0.8, 0.8])
            with c1:
                if url and not url.startswith("local_upload://"):
                    st.markdown(f"[{title}]({url})")
                else:
                    st.markdown(title)
            c2.caption(type_label)
            c3.caption(period)
            c4.caption(status_text)
            with c5:
                checked = st.checkbox("Select", value=(sid in sel_set), key=f"src_sel_{sid}", label_visibility="collapsed")
                if checked and sid not in sel_set:
                    sel_set.add(sid)
                    st.session_state["selected_source_ids"] = list(sel_set)
                elif not checked and sid in sel_set:
                    sel_set.discard(sid)
                    st.session_state["selected_source_ids"] = list(sel_set)
            with c6:
                if st.button("×", key=f"src_del_{sid}", help=f"Remove {title}", use_container_width=True):
                    del_resp = httpx.delete(f"{backend_url}/sources/{sid}", timeout=10.0)
                    if del_resp.status_code == 200:
                        sel_set.discard(sid)
                        st.session_state["selected_source_ids"] = list(sel_set)
                        st.rerun()
                    else:
                        st.error("Remove failed.")
            st.markdown("<hr style='margin:0.15rem 0 0.25rem 0; border-color:#F1F5F9;'/>", unsafe_allow_html=True)

    st.markdown(f"#### Preloaded knowledge base ({len(preloaded_kb)} entries)")
    if preloaded_kb:
        df = pd.DataFrame(preloaded_kb)
        filter_q = st.text_input("Filter preloaded entries by ticker, company, or title", key="kb_filter").strip().lower()
        if filter_q:
            mask = df.apply(
                lambda r: filter_q in str(r.get("ticker", "")).lower()
                or filter_q in str(r.get("company_name", "")).lower()
                or filter_q in str(r.get("title", "")).lower(),
                axis=1,
            )
            df = df[mask]
        cols = [c for c in ["ticker", "company_name", "doc_type", "reporting_period_or_date", "ingestion_status", "title", "source_url"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
    else:
        st.caption("No preloaded entries found.")
