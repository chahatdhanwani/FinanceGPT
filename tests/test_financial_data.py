"""Unit and live tests for Tool 1: Financial Data Tool."""

from pathlib import Path

import pytest

from backend.storage import SQLiteStore
from tools.financial_data import fetch_company_financials, run_financial_data_tool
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
