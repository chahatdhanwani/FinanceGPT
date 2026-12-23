"""Tool 1: Financial Data Tool.

Retrieves structured numerical financial information via `yfinance` with SQLite
TTL caching, canonical line-item normalization, currency/unit metadata, and
graceful handling of invalid tickers and missing fields.

This tool ONLY retrieves data; it does NOT perform ratio calculations or
generate financial interpretations.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import yfinance as yf

from backend.storage import SQLiteStore
from config import DEMO_COMPANIES, settings

logger = logging.getLogger("finsight.tools.financial_data")


# Canonical line-item aliases across yfinance statement rows
INCOME_ALIASES: Dict[str, List[str]] = {
    "revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
    "gross_profit": ["Gross Profit"],
    "operating_income": ["Operating Income", "EBIT", "Operating Profit"],
    "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating", "Net Interest Income"],
}

BALANCE_ALIASES: Dict[str, List[str]] = {
    "total_assets": ["Total Assets"],
    "total_liabilities": ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    "current_assets": ["Current Assets", "Total Current Assets"],
    "current_liabilities": ["Current Liabilities", "Total Current Liabilities"],
    "total_debt": ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"],
    "cash_and_equivalents": [
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Cash",
    ],
    "shareholder_equity": [
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Common Stock Equity",
    ],
}

CASHFLOW_ALIASES: Dict[str, List[str]] = {
    "operating_cash_flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "capital_expenditures": ["Capital Expenditure", "Capital Expenditures"],
    "debt_repayment": ["Repayment Of Debt", "Long Term Debt Payments"],
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _extract_statement_periods(
    df: Optional[pd.DataFrame],
    aliases: Dict[str, List[str]],
    max_periods: int = 3,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Extract standardized line items keyed by ISO period date (newest first)."""
    if df is None or df.empty:
        return {}

    # Normalize column dates and sort newest first
    col_pairs: List[tuple[str, Any]] = []
    for col in df.columns:
        col_str = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
        col_pairs.append((col_str, col))
    col_pairs.sort(key=lambda x: x[0], reverse=True)
    col_pairs = col_pairs[:max_periods]

    index_lookup = {str(idx).strip().lower(): idx for idx in df.index}
    result: Dict[str, Dict[str, Optional[float]]] = {}

    for period_str, raw_col in col_pairs:
        period_data: Dict[str, Optional[float]] = {}
        for canonical_name, candidate_names in aliases.items():
            found_val: Optional[float] = None
            for cand in candidate_names:
                matched_idx = index_lookup.get(cand.lower())
                if matched_idx is not None:
                    found_val = _safe_float(df.loc[matched_idx, raw_col])
                    if found_val is not None:
                        break
            period_data[canonical_name] = found_val
        if any(v is not None for v in period_data.values()):
            result[period_str] = period_data
    return result


def _merge_periods(
    inc_periods: Dict[str, Dict[str, Optional[float]]],
    bal_periods: Dict[str, Dict[str, Optional[float]]],
    cf_periods: Dict[str, Dict[str, Optional[float]]],
    max_periods: int = 3,
) -> tuple[List[str], Dict[str, Dict[str, Optional[float]]]]:
    """Merge income, balance sheet, and cash flow items by reporting period."""
    all_periods = sorted(
        set(inc_periods.keys()) | set(bal_periods.keys()) | set(cf_periods.keys()),
        reverse=True,
    )[:max_periods]
    merged: Dict[str, Dict[str, Optional[float]]] = {}
    for p in all_periods:
        combined: Dict[str, Optional[float]] = {}
        combined.update(inc_periods.get(p, {}))
        combined.update(bal_periods.get(p, {}))
        combined.update(cf_periods.get(p, {}))
        merged[p] = combined
    return all_periods, merged


_TICKER_LIKE_RE = re.compile(r"^[A-Z]{1,6}(?:[.-][A-Z]{1,4})?$")


def search_company_tickers(
    query: str,
    max_results: int = 6,
    store: Optional[SQLiteStore] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Dynamically resolve a company name or ticker via yfinance.Search with SQLite caching."""
    q = (query or "").strip()
    if not q or len(q) < 2:
        return {"query": q, "matches": [], "best_ticker": None, "ambiguous": False, "cache_hit": False}

    db = store or SQLiteStore()
    cache_key = f"yf_search:{q.lower()}"
    if use_cache:
        cached = db.cache_get(cache_key)
        if cached is not None:
            out = dict(cached)
            out["cache_hit"] = True
            return out

    matches: List[Dict[str, Any]] = []
    seen_symbols = set()
    try:
        search_obj = yf.Search(q, max_results=max(max_results * 2, 10))
        for item in search_obj.quotes or []:
            if item.get("quoteType") != "EQUITY":
                continue
            sym = (item.get("symbol") or "").strip().upper()
            if not sym or sym in seen_symbols:
                continue
            seen_symbols.add(sym)
            name = (item.get("shortname") or item.get("longname") or sym).strip()
            exchange = (item.get("exchDisp") or item.get("exchange") or "").strip()
            matches.append(
                {
                    "symbol": sym,
                    "name": name,
                    "exchange": exchange,
                    "quote_type": "EQUITY",
                    "sector": (item.get("sectorDisp") or item.get("sector") or "").strip(),
                }
            )
            if len(matches) >= max_results:
                break
    except Exception as exc:
        logger.warning("yfinance.Search failed for %r: %s", q, exc)
        return {
            "query": q,
            "matches": [],
            "best_ticker": None,
            "ambiguous": False,
            "cache_hit": False,
            "error": str(exc),
        }

    result = {
        "query": q,
        "matches": matches,
        "best_ticker": matches[0]["symbol"] if matches else None,
        "ambiguous": len(matches) > 1,
        "cache_hit": False,
    }
    if use_cache and matches:
        db.cache_set(cache_key, "yf_search", result, ttl_seconds=86400)
    return result


def resolve_company_ticker(
    query: str,
    store: Optional[SQLiteStore] = None,
) -> Optional[str]:
    """Resolve a company name or ticker string to its best public equity ticker, or None."""
    q = (query or "").strip()
    if not q:
        return None
    q_up = q.upper()
    if q_up in DEMO_COMPANIES:
        return q_up
    if " " not in q and _TICKER_LIKE_RE.match(q_up) and q == q_up:
        return q_up
    res = search_company_tickers(q, max_results=5, store=store)
    return res.get("best_ticker")


def fetch_company_financials(
    ticker: str,
    periods: int = 3,
    include_price_history: bool = True,
    price_period: str = "3y",
    store: Optional[SQLiteStore] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Fetch structured financial statements, profile, and prices for one ticker."""
    clean_ticker = (ticker or "").strip().upper()
    if not clean_ticker or not clean_ticker.replace(".", "").replace("-", "").isalnum():
        return {
            "ticker": clean_ticker,
            "valid": False,
            "error": f"Invalid ticker symbol format: '{ticker}'",
            "data_origin": "live",
        }

    db = store or SQLiteStore()
    stmt_cache_key = f"fin_data:{clean_ticker}:p{periods}"
    price_cache_key = f"fin_price:{clean_ticker}:{price_period}"

    cached_stmt = db.cache_get(stmt_cache_key) if use_cache else None
    cached_price = db.cache_get(price_cache_key) if (use_cache and include_price_history) else None

    if cached_stmt is not None and (not include_price_history or cached_price is not None):
        out = dict(cached_stmt)
        if include_price_history:
            out["price_history"] = cached_price
        out["cache_hit"] = True
        return out

    try:
        tk = yf.Ticker(clean_ticker)
        info = tk.info or {}
        inc_df = tk.income_stmt
        bal_df = tk.balance_sheet
        cf_df = tk.cashflow
    except Exception as exc:
        logger.warning("yfinance API error for %s: %s", clean_ticker, exc)
        return {
            "ticker": clean_ticker,
            "valid": False,
            "error": f"Failed to retrieve data for '{clean_ticker}' from yfinance: {exc}",
            "source": "yfinance",
            "retrieved_at": _utc_now_iso(),
            "data_origin": "live",
            "cache_hit": False,
        }

    has_info = bool(info.get("longName") or info.get("shortName") or info.get("regularMarketPrice") or info.get("marketCap"))
    inc_p = _extract_statement_periods(inc_df, INCOME_ALIASES, max_periods=periods)
    bal_p = _extract_statement_periods(bal_df, BALANCE_ALIASES, max_periods=periods)
    cf_p = _extract_statement_periods(cf_df, CASHFLOW_ALIASES, max_periods=periods)
    reporting_periods, statements_by_period = _merge_periods(inc_p, bal_p, cf_p, max_periods=periods)

    if not has_info and not reporting_periods:
        return {
            "ticker": clean_ticker,
            "valid": False,
            "error": f"No financial data found for ticker '{clean_ticker}'. It may be invalid or delisted.",
            "source": "yfinance",
            "retrieved_at": _utc_now_iso(),
            "data_origin": "live",
            "cache_hit": False,
        }

    # Track missing fields per period for full transparency
    missing_fields: Dict[str, List[str]] = {}
    for period_str, row in statements_by_period.items():
        missing = [k for k, v in row.items() if v is None]
        if missing:
            missing_fields[period_str] = missing

    demo_meta = DEMO_COMPANIES.get(clean_ticker)
    currency = info.get("financialCurrency") or info.get("currency") or "USD"
    profile = {
        "company_name": info.get("longName") or info.get("shortName") or (demo_meta.name if demo_meta else clean_ticker),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "exchange": info.get("exchange"),
        "country": info.get("country"),
        "website": info.get("website"),
        "market_cap": _safe_float(info.get("marketCap")),
        "current_price": _safe_float(info.get("currentPrice") or info.get("regularMarketPrice")),
        "shares_outstanding": _safe_float(info.get("sharesOutstanding")),
        "currency": currency,
        "price_currency": info.get("currency") or currency,
        "summary": (info.get("longBusinessSummary") or "")[:600],
    }

    payload: Dict[str, Any] = {
        "ticker": clean_ticker,
        "valid": True,
        "profile": profile,
        "currency": currency,
        "unit": f"{currency}_raw",
        "reporting_periods": reporting_periods,
        "statements_by_period": statements_by_period,
        "missing_fields": missing_fields,
        "source": "yfinance",
        "source_url": f"https://finance.yahoo.com/quote/{clean_ticker}/financials",
        "retrieved_at": _utc_now_iso(),
        "data_origin": "live",
        "cache_hit": False,
    }

    if use_cache:
        db.cache_set(
            cache_key=stmt_cache_key,
            namespace="financial_data",
            payload=payload,
            ttl_seconds=settings.finance_cache_ttl_seconds,
        )

    if include_price_history:
        price_history: List[Dict[str, Any]] = []
        if cached_price is not None:
            price_history = cached_price
        else:
            try:
                hist_df = tk.history(period=price_period, interval="1wk")
                if hist_df is not None and not hist_df.empty:
                    for idx, row in hist_df.iterrows():
                        close_val = _safe_float(row.get("Close"))
                        if close_val is not None:
                            date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                            price_history.append({"date": date_str, "close": round(close_val, 4)})
                if use_cache and price_history:
                    db.cache_set(
                        cache_key=price_cache_key,
                        namespace="price_history",
                        payload=price_history,
                        ttl_seconds=settings.price_cache_ttl_seconds,
                    )
            except Exception as exc:
                logger.warning("Price history error for %s: %s", clean_ticker, exc)
        payload["price_history"] = price_history

    return payload


def run_financial_data_tool(
    tickers: Sequence[str],
    periods: int = 3,
    include_price_history: bool = True,
    store: Optional[SQLiteStore] = None,
) -> Dict[str, Any]:
    """Retrieve structured financial data for one or more company tickers."""
    cleaned = []
    seen = set()
    for t in tickers:
        u = (t or "").strip().upper()
        if u and u not in seen:
            seen.add(u)
            cleaned.append(u)

    if not cleaned:
        return {
            "status": "error",
            "error": "At least one company ticker symbol must be provided.",
            "companies": {},
        }

    companies: Dict[str, Any] = {}
    valid_count = 0
    for tk in cleaned:
        res = fetch_company_financials(
            ticker=tk,
            periods=periods,
            include_price_history=include_price_history,
            store=store,
        )
        companies[tk] = res
        if res.get("valid"):
            valid_count += 1

    status = "ok" if valid_count == len(cleaned) else ("partial" if valid_count > 0 else "error")
    return {
        "status": status,
        "tickers_requested": cleaned,
        "valid_tickers": [t for t, d in companies.items() if d.get("valid")],
        "invalid_tickers": [t for t, d in companies.items() if not d.get("valid")],
        "companies": companies,
        "source": "yfinance",
        "retrieved_at": _utc_now_iso(),
    }
