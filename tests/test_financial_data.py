"""Unit and live tests for Tool 1: Financial Data Tool."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.storage import SQLiteStore
from tools.financial_data import fetch_company_financials, run_financial_data_tool, search_company_tickers
from tools.financial_calculator import run_financial_calculation_tool


def test_invalid_ticker_format_rejected(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "cache.db")
    res = fetch_company_financials("BAD TICKER!!", store=store)
    assert res["valid"] is False
    assert "Invalid ticker" in res["error"]


def test_empty_ticker_list_returns_error(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "cache.db")
    res = run_financial_data_tool([], store=store)
    assert res["status"] == "error"


def test_dynamic_company_search_filters_equities_and_caches(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "search_cache.db")
    fake_quotes = [
        {"symbol": "SILVERCASE.NS", "shortname": "ZERODHAAMC - SILVERCASE", "exchDisp": "NSE", "quoteType": "ETF"},
        {"symbol": "RELIANCE.NS", "shortname": "RELIANCE INDUSTRIES LTD", "exchDisp": "NSE", "quoteType": "EQUITY"},
        {"symbol": "RELIANCE.BO", "shortname": "RELIANCE INDUSTRIES LTD.", "exchDisp": "Bombay", "quoteType": "EQUITY"},
    ]
    with patch("tools.financial_data.yf.Search", return_value=SimpleNamespace(quotes=fake_quotes)) as mock_search:
        res1 = search_company_tickers("Reliance Industries", store=store)
        assert res1["best_ticker"] == "RELIANCE.NS"
        assert res1["ambiguous"] is True
        assert len(res1["matches"]) == 2
        assert all(m["quote_type"] == "EQUITY" for m in res1["matches"])
        assert res1["cache_hit"] is False

        # Second call hits SQLite cache without calling yf.Search again
        res2 = search_company_tickers("Reliance Industries", store=store)
        assert res2["cache_hit"] is True
        assert res2["best_ticker"] == "RELIANCE.NS"
        assert mock_search.call_count == 1

    # Private company returning only ETFs should yield 0 equity matches
    etf_only = [{"symbol": "SILVERCASE.NS", "shortname": "ZERODHAAMC", "exchDisp": "NSE", "quoteType": "ETF"}]
    with patch("tools.financial_data.yf.Search", return_value=SimpleNamespace(quotes=etf_only)):
        priv = search_company_tickers("Zerodha", store=store)
        assert priv["best_ticker"] is None
        assert priv["matches"] == []


@pytest.mark.live
def test_live_yfinance_demo_companies_and_cache(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "live_cache.db")
    data_res = run_financial_data_tool(["AAPL", "MSFT"], periods=3, store=store)
    assert data_res["status"] == "ok"
    assert data_res["valid_tickers"] == ["AAPL", "MSFT"]

    for tk in ("AAPL", "MSFT"):
        comp = data_res["companies"][tk]
        assert comp["valid"] is True
        assert comp["currency"] == "USD"
        assert len(comp["reporting_periods"]) >= 2
        latest = comp["reporting_periods"][0]
        assert comp["statements_by_period"][latest]["revenue"] is not None

    # Second call should hit SQLite cache
    cached = fetch_company_financials("AAPL", periods=3, store=store)
    assert cached["cache_hit"] is True

    # Feed directly into Tool 4 for deterministic comparison
    calc = run_financial_calculation_tool(data_res["companies"])
    assert calc["status"] == "ok"
    assert len(calc["comparison_table"]) == 11
    assert any("fiscal year-end" in w.lower() for w in calc["compatibility_warnings"])


@pytest.mark.live
def test_live_invalid_ticker_handled_gracefully(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "live_inv.db")
    res = fetch_company_financials("ZZZZNOTREAL999", store=store, use_cache=False)
    assert res["valid"] is False


@pytest.mark.live
def test_live_dynamic_company_name_resolution_and_calculations(tmp_path: Path) -> None:
    store = SQLiteStore(db_path=tmp_path / "live_dyn.db")
    expected = {
        "Netflix": "NFLX",
        "Morgan Stanley": "MS",
        "Spotify": "SPOT",
        "Airbnb": "ABNB",
        "Reliance Industries": "RELIANCE.NS",
        "Tata Consultancy Services": "TCS.NS",
        "Berkshire Hathaway": "BRK-B",
    }
    for name, expected_sym in expected.items():
        res = search_company_tickers(name, store=store)
        assert res["best_ticker"] == expected_sym, f"{name} -> {res}"

    # Verify out-of-KB financials & calculations for Spotify and Netflix
    fin = run_financial_data_tool(["SPOT", "NFLX"], periods=3, store=store)
    assert fin["status"] == "ok"
    calc = run_financial_calculation_tool(fin["companies"])
    assert calc["status"] == "ok"
    assert "SPOT" in calc["companies"] and "NFLX" in calc["companies"]
    assert calc["companies"]["NFLX"]["valid"] is True
