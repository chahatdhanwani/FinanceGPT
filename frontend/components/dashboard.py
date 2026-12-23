"""Companies financial overview page with unified search and responsive layout."""

from __future__ import annotations

import re

import httpx
import pandas as pd
import streamlit as st

from config import DEMO_COMPANIES
from frontend.components.charts import (
    build_margins_chart,
    build_price_history_chart,
    build_revenue_profit_chart,
)


def _fmt_compact_currency(val: float | None, currency: str = "USD") -> str:
    if val is None:
        return "N/A"
    if abs(val) >= 1e12:
        return f"{currency} {val / 1e12:,.1f}T"
    if abs(val) >= 1e9:
        return f"{currency} {val / 1e9:,.1f}B"
    if abs(val) >= 1e6:
        return f"{currency} {val / 1e6:,.1f}M"
    return f"{currency} {val:,.1f}"


_DIRECT_TICKER_RE = re.compile(r"^[A-Z]{1,6}(?:[.-][A-Z]{1,4})?$")


def _lookup_company_matches(backend_url: str, raw_query: str) -> dict:
    q = (raw_query or "").strip()
    if not q:
        return {"matches": [{"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ"}], "best_ticker": "AAPL", "ambiguous": False}
    q_up = q.upper()
    if q_up in DEMO_COMPANIES:
        meta = DEMO_COMPANIES[q_up]
        return {"matches": [{"symbol": q_up, "name": meta.name, "exchange": "US"}], "best_ticker": q_up, "ambiguous": False}
    if " " not in q and q == q_up and _DIRECT_TICKER_RE.match(q_up):
        return {"matches": [{"symbol": q_up, "name": q_up, "exchange": ""}], "best_ticker": q_up, "ambiguous": False}

    cache_key = f"search_cache_{q.lower()}"
    if cache_key in st.session_state:
        return st.session_state[cache_key]
    try:
        r = httpx.get(f"{backend_url}/companies/search", params={"q": q, "max_results": 6}, timeout=12.0)
        if r.status_code == 200:
            data = r.json()
            st.session_state[cache_key] = data
            return data
    except Exception as exc:
        return {"matches": [], "best_ticker": None, "ambiguous": False, "error": str(exc)}
    return {"matches": [], "best_ticker": None, "ambiguous": False}


def render_company_dashboard(backend_url: str) -> None:
    st.markdown("### Companies")
    st.caption("Enter any company name or ticker symbol (preloaded or external via yfinance).")

    c_in, c_btn = st.columns([4, 1])
    with c_in:
        raw_query = st.text_input(
            "Company name or ticker",
            value=st.session_state.get("company_search_query", "AAPL"),
            placeholder="e.g., AAPL, Apple, MSFT, GOOGL, NVDA",
            label_visibility="collapsed",
            key="company_search_input",
        )
    with c_btn:
        load_clicked = st.button("Load", use_container_width=True, type="primary")

    search_res = _lookup_company_matches(backend_url, raw_query)
    matches = search_res.get("matches", [])
    st.session_state["company_search_query"] = raw_query

    if not matches:
        st.info(
            f"No publicly traded equity found for '{raw_query}'. "
            "It may be a private company, delisted, or misspelled—try entering its exact stock ticker."
        )
        return

    if len(matches) > 1:
        selected_match = st.selectbox(
            "Matching companies & exchanges",
            options=matches,
            format_func=lambda m: f"{m['symbol']} — {m['name']}" + (f" ({m['exchange']})" if m.get("exchange") else ""),
            key=f"match_sel_{raw_query.strip().lower()}",
        )
        ticker = selected_match["symbol"]
    else:
        ticker = matches[0]["symbol"]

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
    price_currency = prof.get("price_currency") or currency
    latest = calc.get("latest_period")
    stmts = fin.get("statements_by_period", {})
    latest_stmt = stmts.get(latest, {}) if latest else {}
    latest_metrics = calc.get("metrics_by_period", {}).get(latest, {}) if latest else {}

    curr_label = f"Statements: {currency} | Market: {price_currency}" if price_currency != currency else f"Currency: {currency}"
    st.markdown(f"#### {prof.get('company_name', ticker)} ({ticker})")
    st.caption(
        f"Sector: {prof.get('sector') or 'N/A'} | Exchange: {prof.get('exchange') or 'N/A'} | "
        f"Fiscal Year-End: {latest or 'N/A'} | {curr_label} | Source: yfinance"
    )

    # 2 rows of 3 KPIs so values and labels never truncate on narrow screens
    r1c1, r1c2, r1c3 = st.columns(3)
    r1c1.metric("Market Cap", _fmt_compact_currency(prof.get("market_cap"), price_currency))
    r1c2.metric("Revenue", _fmt_compact_currency(latest_stmt.get("revenue"), currency))
    r1c3.metric("Net Income", _fmt_compact_currency(latest_stmt.get("net_income"), currency))

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.metric("Current Ratio", latest_metrics.get("current_ratio", {}).get("formatted_value", "N/A"))
    r2c2.metric("Debt / Equity", latest_metrics.get("debt_to_equity", {}).get("formatted_value", "N/A"))
    r2c3.metric("Free Cash Flow", latest_metrics.get("free_cash_flow", {}).get("formatted_value", "N/A"))

    # Stack charts vertically for clean readability across all viewport widths
    st.plotly_chart(build_revenue_profit_chart(ticker, stmts, currency), use_container_width=True)
    st.plotly_chart(build_margins_chart(ticker, calc.get("metrics_by_period", {})), use_container_width=True)

    if fin.get("price_history"):
        st.plotly_chart(
            build_price_history_chart(ticker, fin["price_history"], prof.get("price_currency", currency)),
            use_container_width=True,
        )

    st.markdown(f"#### Financial Ratios ({latest or 'N/A'})")
    if latest_metrics:
        rows = [
            {
                "Metric": m_key.replace("_", " ").title(),
                "Value": m_obj.get("formatted_value", "N/A"),
                "Period": m_obj.get("period", latest),
                "Status": m_obj.get("status", ""),
                "Formula": m_obj.get("formula", ""),
            }
            for m_key, m_obj in latest_metrics.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if stmts:
        st.markdown(f"#### Financial Statement Summary ({currency})")
        stmt_rows = []
        for period in sorted(stmts.keys(), reverse=True):
            row = stmts[period]
            stmt_rows.append(
                {
                    "Period": period,
                    "Revenue": _fmt_compact_currency(row.get("revenue"), currency),
                    "Gross Profit": _fmt_compact_currency(row.get("gross_profit"), currency),
                    "Operating Income": _fmt_compact_currency(row.get("operating_income"), currency),
                    "Net Income": _fmt_compact_currency(row.get("net_income"), currency),
                    "Total Assets": _fmt_compact_currency(row.get("total_assets"), currency),
                    "Total Debt": _fmt_compact_currency(row.get("total_debt"), currency),
                    "Cash": _fmt_compact_currency(row.get("cash_and_equivalents"), currency),
                    "Equity": _fmt_compact_currency(row.get("shareholder_equity"), currency),
                }
            )
        st.dataframe(pd.DataFrame(stmt_rows), use_container_width=True, hide_index=True)
