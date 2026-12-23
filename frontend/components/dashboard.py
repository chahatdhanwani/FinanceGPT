"""Companies financial overview page with searchable company/ticker selector."""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st

from config import DEMO_COMPANIES
from frontend.components.charts import (
    build_margins_chart,
    build_price_history_chart,
    build_revenue_profit_chart,
)


def _fmt_big_currency(val: float | None, currency: str = "USD") -> str:
    if val is None:
        return "N/A"
    if abs(val) >= 1e12:
        return f"{currency} {val / 1e12:,.2f}T"
    if abs(val) >= 1e9:
        return f"{currency} {val / 1e9:,.2f}B"
    if abs(val) >= 1e6:
        return f"{currency} {val / 1e6:,.2f}M"
    return f"{currency} {val:,.2f}"


def render_company_dashboard(backend_url: str) -> None:
    st.markdown("### Companies")
    st.caption("Search preloaded companies or enter any valid public ticker supported by yfinance.")

    col_sel, col_custom, col_btn = st.columns([2.5, 1.8, 0.9])
    with col_sel:
        selected_demo = st.selectbox(
            "Search by company name or ticker",
            options=list(DEMO_COMPANIES.keys()),
            format_func=lambda t: f"{t} — {DEMO_COMPANIES[t].name} ({DEMO_COMPANIES[t].sector})",
        )
    with col_custom:
        custom_ticker = st.text_input("Or enter external ticker", placeholder="e.g., GOOGL, META, NFLX").strip().upper()
    with col_btn:
        st.write("")
        st.write("")
        load_clicked = st.button("Load", use_container_width=True, type="primary")

    ticker = custom_ticker or selected_demo
    if f"overview_{ticker}" not in st.session_state or load_clicked:
        with st.spinner(f"Loading financial data for {ticker}..."):
            try:
                resp = httpx.get(f"{backend_url}/companies/{ticker}", timeout=30.0)
                if resp.status_code == 200:
                    st.session_state[f"overview_{ticker}"] = resp.json()
                else:
                    st.error(resp.json().get("detail", f"Failed to load {ticker}."))
                    return
            except Exception as exc:
                st.error(f"Backend connection error: {exc}")
                return

    payload = st.session_state.get(f"overview_{ticker}")
    if not payload:
        return

    fin = payload["financial_data"]
    calc = payload["calculated_metrics"]
    prof = fin.get("profile", {})
    currency = fin.get("currency", "USD")
    latest = calc.get("latest_period")
    stmts = fin.get("statements_by_period", {})
    latest_stmt = stmts.get(latest, {}) if latest else {}
    latest_metrics = calc.get("metrics_by_period", {}).get(latest, {}) if latest else {}

    st.markdown(f"#### {prof.get('company_name', ticker)} ({ticker})")
    st.caption(
        f"Sector: {prof.get('sector') or 'N/A'} | Industry: {prof.get('industry') or 'N/A'} | "
        f"Exchange: {prof.get('exchange') or 'N/A'} | Reporting Period: {latest or 'N/A'} | "
        f"Currency: {currency} | Data Source: yfinance"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Market Cap", _fmt_big_currency(prof.get("market_cap"), currency))
    k2.metric("Revenue", _fmt_big_currency(latest_stmt.get("revenue"), currency))
    k3.metric("Net Income", _fmt_big_currency(latest_stmt.get("net_income"), currency))
    k4.metric("Current Ratio", latest_metrics.get("current_ratio", {}).get("formatted_value", "N/A"))
    k5.metric("Debt / Equity", latest_metrics.get("debt_to_equity", {}).get("formatted_value", "N/A"))
    k6.metric("Free Cash Flow", latest_metrics.get("free_cash_flow", {}).get("formatted_value", "N/A"))

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(build_revenue_profit_chart(ticker, stmts, currency), use_container_width=True)
    with c_right:
        st.plotly_chart(build_margins_chart(ticker, calc.get("metrics_by_period", {})), use_container_width=True)

    if fin.get("price_history"):
        st.plotly_chart(
            build_price_history_chart(ticker, fin["price_history"], prof.get("price_currency", currency)),
            use_container_width=True,
        )

    st.markdown("#### Financial Ratios")
    if latest_metrics:
        rows = []
        for m_key, m_obj in latest_metrics.items():
            rows.append(
                {
                    "Metric": m_key.replace("_", " ").title(),
                    "Value": m_obj.get("formatted_value", "N/A"),
                    "Period": m_obj.get("period", latest),
                    "Status": m_obj.get("status", ""),
                    "Formula": m_obj.get("formula", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if stmts:
        st.markdown(f"#### Financial Statement Summary ({currency})")
        stmt_rows = []
        for period in sorted(stmts.keys(), reverse=True):
            row = stmts[period]
            stmt_rows.append(
                {
                    "Period": period,
                    "Revenue": _fmt_big_currency(row.get("revenue"), currency),
                    "Gross Profit": _fmt_big_currency(row.get("gross_profit"), currency),
                    "Operating Income": _fmt_big_currency(row.get("operating_income"), currency),
                    "Net Income": _fmt_big_currency(row.get("net_income"), currency),
                    "Total Assets": _fmt_big_currency(row.get("total_assets"), currency),
                    "Total Debt": _fmt_big_currency(row.get("total_debt"), currency),
                    "Cash Reserves": _fmt_big_currency(row.get("cash_and_equivalents"), currency),
                    "Shareholder Equity": _fmt_big_currency(row.get("shareholder_equity"), currency),
                }
            )
        st.dataframe(pd.DataFrame(stmt_rows), use_container_width=True, hide_index=True)
