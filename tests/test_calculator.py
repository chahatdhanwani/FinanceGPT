"""Unit tests for Tool 4: Financial Calculation Tool."""

import pytest

from tools.financial_calculator import (
    RISK_DISCLAIMER,
    calculate_company_metrics,
    run_financial_calculation_tool,
)


def _sample_company(
    ticker: str = "TEST",
    currency: str = "USD",
    p1: str = "2025-12-31",
    p0: str = "2024-12-31",
    rev1: float = 1200.0,
    rev0: float = 1000.0,
    gp1: float = 600.0,
    op1: float = 300.0,
    ni1: float = 240.0,
    int_exp1: float = 20.0,
    assets1: float = 2000.0,
    ca1: float = 500.0,
    cl1: float = 250.0,
    debt1: float = 400.0,
    equity1: float = 1000.0,
    ocf1: float = 320.0,
    capex1: float = -70.0,
    debt_repay1: float | None = 80.0,
) -> dict:
    return {
        "ticker": ticker,
        "valid": True,
        "currency": currency,
        "profile": {"company_name": f"{ticker} Corp"},
        "statements_by_period": {
            p1: {
                "revenue": rev1,
                "gross_profit": gp1,
                "operating_income": op1,
                "net_income": ni1,
                "interest_expense": int_exp1,
                "total_assets": assets1,
                "current_assets": ca1,
                "current_liabilities": cl1,
                "total_debt": debt1,
                "shareholder_equity": equity1,
                "operating_cash_flow": ocf1,
                "capital_expenditures": capex1,
                "debt_repayment": debt_repay1,
            },
            p0: {
                "revenue": rev0,
                "gross_profit": 450.0,
                "operating_income": 200.0,
                "net_income": 150.0,
                "interest_expense": 20.0,
                "total_assets": 1800.0,
                "current_assets": 450.0,
                "current_liabilities": 250.0,
                "total_debt": 350.0,
                "shareholder_equity": 900.0,
                "operating_cash_flow": 250.0,
                "capital_expenditures": -50.0,
                "debt_repayment": None,
            },
        },
    }


def test_all_11_metrics_exact_values() -> None:
    res = calculate_company_metrics(_sample_company())
    assert res["valid"] is True
    m = res["metrics_by_period"]["2025-12-31"]

    assert m["revenue_growth"]["value"] == pytest.approx(0.20, abs=1e-4)
    assert m["gross_profit_margin"]["value"] == pytest.approx(0.50, abs=1e-4)
    assert m["operating_profit_margin"]["value"] == pytest.approx(0.25, abs=1e-4)
    assert m["net_profit_margin"]["value"] == pytest.approx(0.20, abs=1e-4)
    assert m["debt_to_equity"]["value"] == pytest.approx(0.40, abs=1e-4)
    assert m["current_ratio"]["value"] == pytest.approx(2.00, abs=1e-4)
    assert m["return_on_equity"]["value"] == pytest.approx(0.24, abs=1e-4)
    assert m["return_on_assets"]["value"] == pytest.approx(0.12, abs=1e-4)
    assert m["interest_coverage"]["value"] == pytest.approx(15.0, abs=1e-4)
    assert m["free_cash_flow"]["value"] == pytest.approx(250.0, abs=1e-4)
    # DSCR: 320 / (20 + 80) = 3.20
    assert m["debt_service_coverage"]["value"] == pytest.approx(3.20, abs=1e-4)
    assert m["debt_service_coverage"]["status"] == "computed"


def test_dscr_omitted_when_debt_repayment_missing() -> None:
    res = calculate_company_metrics(_sample_company(debt_repay1=None))
    dscr = res["metrics_by_period"]["2025-12-31"]["debt_service_coverage"]
    assert dscr["status"] == "unavailable"
    assert dscr["value"] is None
    assert "debt_repayment" in dscr["limitations"][0]


def test_zero_and_negative_denominators() -> None:
    res = calculate_company_metrics(
        _sample_company(cl1=0.0, equity1=-100.0, int_exp1=0.0)
    )
    m = res["metrics_by_period"]["2025-12-31"]
    assert m["current_ratio"]["status"] == "unavailable"
    assert "Division by zero" in m["current_ratio"]["limitations"][0]

    assert m["debt_to_equity"]["status"] == "warning"
    assert m["debt_to_equity"]["value"] is None
    assert "negative denominator" in m["debt_to_equity"]["limitations"][0].lower()

    assert m["return_on_equity"]["status"] == "warning"
    assert m["return_on_equity"]["value"] is None

    assert m["interest_coverage"]["status"] == "unavailable"


def test_risk_indicators_triggered_with_disclaimer() -> None:
    risky = _sample_company(
        rev1=800.0,      # -20% decline
        op1=10.0,        # low margin + low ICR (10/20 = 0.5x)
        ni1=-20.0,
        ca1=150.0,       # CR = 0.60x (< 1.0)
        cl1=250.0,
        debt1=700.0,     # +100% debt increase vs 350
        ocf1=-50.0,      # negative FCF
        capex1=-40.0,
    )
    res = calculate_company_metrics(risky)
    names = {ind["indicator"] for ind in res["risk_indicators"]}
    assert "Increasing Debt" in names
    assert "Declining Revenue" in names
    assert "Negative Free Cash Flow" in names
    assert "Poor Liquidity" in names
    assert "Low Interest Coverage" in names
    assert all(ind["disclaimer"] == RISK_DISCLAIMER for ind in res["risk_indicators"])


def test_multi_company_comparison_flags_currency_and_fiscal_mismatch() -> None:
    a = _sample_company(ticker="AAPL", currency="USD", p1="2026-09-26", p0="2025-09-27")
    b = _sample_company(ticker="SAP", currency="EUR", p1="2025-12-31", p0="2024-12-31")
    out = run_financial_calculation_tool({"AAPL": a, "SAP": b})
    assert out["status"] == "ok"
    assert len(out["comparison_table"]) == 11
    warnings_text = " ".join(out["compatibility_warnings"]).lower()
    assert "currency mismatch" in warnings_text
    assert "fiscal year-end dates differ" in warnings_text


def test_bank_marks_unclassified_ratios_not_applicable() -> None:
    bank = _sample_company(ticker="JPM", gp1=None, ca1=None, cl1=None)
    bank["profile"] = {"company_name": "JPMorgan Chase & Co.", "sector": "Financial Services", "industry": "Banks - Diversified"}
    res = calculate_company_metrics(bank)
    assert res["is_financial_institution"] is True
    m = res["metrics_by_period"]["2025-12-31"]
    assert m["current_ratio"]["status"] == "not_applicable"
    assert m["gross_profit_margin"]["status"] == "not_applicable"
    assert m["debt_to_equity"]["status"] == "warning"  # carries bank leverage limitation note


def test_comparison_table_respects_metric_aliases() -> None:
    a = _sample_company(ticker="AAPL")
    b = _sample_company(ticker="MSFT")
    out = run_financial_calculation_tool(
        {"AAPL": a, "MSFT": b},
        requested_metrics=["gross_margin", "operating_margin", "net_profit_margin"],
    )
    table_metrics = [r["metric"] for r in out["comparison_table"]]
    assert "gross_profit_margin" in table_metrics
    assert "operating_profit_margin" in table_metrics
    assert "net_profit_margin" in table_metrics
