"""Tool 4: Financial Calculation Tool.

Performs accurate, deterministic financial calculations using Python, Pandas,
and NumPy. Never delegates arithmetic to the LLM.

Supports:
- Revenue growth (YoY and multi-year CAGR)
- Gross profit margin
- Operating profit margin
- Net profit margin
- Debt-to-equity ratio
- Current ratio
- Return on equity (ROE)
- Return on assets (ROA)
- Interest coverage ratio
- Free cash flow
- Debt service coverage ratio (DSCR — only when required inputs exist)
- Historical trend analysis across reporting periods
- Multi-company numerical comparisons (without a separate comparison tool)
- Explainable heuristic financial risk indicators with transparent thresholds
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config import DEFAULT_RISK_THRESHOLDS


RISK_DISCLAIMER = (
    "Heuristic analytical indicator derived from historical financial statements; "
    "not a credit rating, default probability, or investment recommendation."
)


def _is_num(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return not (np.isnan(float(val)) or np.isinf(float(val)))
    except (TypeError, ValueError):
        return False


def _metric_result(
    name: str,
    value: Optional[float],
    formula: str,
    inputs_used: Dict[str, Any],
    period: str,
    currency: str,
    unit: str,
    status: str = "computed",
    limitations: Optional[List[str]] = None,
    display_format: str = "ratio",
) -> Dict[str, Any]:
    formatted = "N/A"
    rounded_val = None
    if value is not None and _is_num(value):
        rounded_val = round(float(value), 4)
        if display_format == "pct":
            formatted = f"{rounded_val * 100:.2f}%"
        elif display_format == "currency":
            abs_v = abs(rounded_val)
            if abs_v >= 1e9:
                formatted = f"{currency} {rounded_val / 1e9:,.2f}B"
            elif abs_v >= 1e6:
                formatted = f"{currency} {rounded_val / 1e6:,.2f}M"
            else:
                formatted = f"{currency} {rounded_val:,.2f}"
        else:
            formatted = f"{rounded_val:.2f}x"

    return {
        "metric": name,
        "value": rounded_val,
        "formatted_value": formatted,
        "formula": formula,
        "inputs_used": inputs_used,
        "period": period,
        "currency": currency,
        "unit": unit,
        "status": status,
        "limitations": limitations or [],
    }


def _safe_ratio(
    name: str,
    numerator: Optional[float],
    denominator: Optional[float],
    formula: str,
    num_label: str,
    den_label: str,
    period: str,
    currency: str,
    display_format: str = "ratio",
    abs_denominator: bool = False,
    allow_negative_denominator: bool = False,
    extra_limitations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    inputs = {num_label: numerator, den_label: denominator}
    lims = list(extra_limitations or [])

    if not _is_num(numerator) or not _is_num(denominator):
        missing = [k for k, v in inputs.items() if not _is_num(v)]
        return _metric_result(
            name=name,
            value=None,
            formula=formula,
            inputs_used=inputs,
            period=period,
            currency=currency,
            unit=display_format,
            status="unavailable",
            limitations=[f"Missing required input(s): {', '.join(missing)}."],
            display_format=display_format,
        )

    num_f = float(numerator)
    den_f = abs(float(denominator)) if abs_denominator else float(denominator)

    if den_f == 0.0:
        return _metric_result(
            name=name,
            value=None,
            formula=formula,
            inputs_used=inputs,
            period=period,
            currency=currency,
            unit=display_format,
            status="unavailable",
            limitations=[f"Division by zero: {den_label} is 0."],
            display_format=display_format,
        )

    if den_f < 0.0 and not allow_negative_denominator:
        lims.append(f"Unsuitable negative denominator ({den_label} = {den_f:,.2f}); ratio omitted to prevent misleading sign.")
        return _metric_result(
            name=name,
            value=None,
            formula=formula,
            inputs_used=inputs,
            period=period,
            currency=currency,
            unit=display_format,
            status="warning",
            limitations=lims,
            display_format=display_format,
        )

    return _metric_result(
        name=name,
        value=num_f / den_f,
        formula=formula,
        inputs_used=inputs,
        period=period,
        currency=currency,
        unit=display_format,
        status="warning" if lims else "computed",
        limitations=lims,
        display_format=display_format,
    )


def calculate_company_metrics(
    company_data: Dict[str, Any],
    risk_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute all 11 deterministic financial metrics, trends, and risk indicators for one company."""
    ticker = company_data.get("ticker", "UNKNOWN")
    if not company_data.get("valid"):
        return {
            "ticker": ticker,
            "valid": False,
            "error": company_data.get("error", "Unavailable company data."),
            "metrics_by_period": {},
            "trends": {},
            "risk_indicators": [],
        }

    thresholds = dict(DEFAULT_RISK_THRESHOLDS)
    if risk_thresholds:
        thresholds.update(risk_thresholds)

    currency = company_data.get("currency", "USD")
    profile = company_data.get("profile", {}) or {}
    sector_str = (profile.get("sector") or "").lower()
    industry_str = (profile.get("industry") or "").lower()
    is_financial_institution = any(
        kw in sector_str or kw in industry_str
        for kw in ("financial", "bank", "insurance", "capital markets", "credit services")
    )
    statements: Dict[str, Dict[str, Optional[float]]] = company_data.get("statements_by_period", {})
    periods = sorted(statements.keys(), reverse=True)

    metrics_by_period: Dict[str, Dict[str, Any]] = {}

    for idx, period in enumerate(periods):
        row = statements[period]
        prev_period = periods[idx + 1] if idx + 1 < len(periods) else None
        prev_row = statements[prev_period] if prev_period else None

        rev = row.get("revenue")
        gp = row.get("gross_profit")
        op_inc = row.get("operating_income")
        net_inc = row.get("net_income")
        int_exp = row.get("interest_expense")
        tot_assets = row.get("total_assets")
        curr_assets = row.get("current_assets")
        curr_liab = row.get("current_liabilities")
        tot_debt = row.get("total_debt")
        equity = row.get("shareholder_equity")
        ocf = row.get("operating_cash_flow")
        capex = row.get("capital_expenditures")
        debt_repay = row.get("debt_repayment")

        period_metrics: Dict[str, Any] = {}

        # 1. Revenue growth (YoY)
        if prev_row and _is_num(rev) and _is_num(prev_row.get("revenue")):
            prev_rev = float(prev_row["revenue"])
            if prev_rev > 0:
                growth = (float(rev) - prev_rev) / prev_rev
                period_metrics["revenue_growth"] = _metric_result(
                    name="revenue_growth",
                    value=growth,
                    formula="(Revenue_t - Revenue_{t-1}) / Revenue_{t-1}",
                    inputs_used={"revenue_current": rev, "revenue_previous": prev_rev, "previous_period": prev_period},
                    period=period,
                    currency=currency,
                    unit="pct",
                    display_format="pct",
                )
            else:
                period_metrics["revenue_growth"] = _metric_result(
                    name="revenue_growth",
                    value=None,
                    formula="(Revenue_t - Revenue_{t-1}) / Revenue_{t-1}",
                    inputs_used={"revenue_current": rev, "revenue_previous": prev_rev},
                    period=period,
                    currency=currency,
                    unit="pct",
                    status="unavailable",
                    limitations=["Prior-period revenue is zero or negative."],
                    display_format="pct",
                )
        else:
            period_metrics["revenue_growth"] = _metric_result(
                name="revenue_growth",
                value=None,
                formula="(Revenue_t - Revenue_{t-1}) / Revenue_{t-1}",
                inputs_used={"revenue_current": rev, "previous_period": prev_period},
                period=period,
                currency=currency,
                unit="pct",
                status="unavailable",
                limitations=["Prior annual period revenue required for YoY growth."],
                display_format="pct",
            )

        # 2. Gross profit margin
        if is_financial_institution and not _is_num(gp):
            period_metrics["gross_profit_margin"] = _metric_result(
                name="gross_profit_margin",
                value=None,
                formula="Gross Profit / Revenue",
                inputs_used={"gross_profit": gp, "revenue": rev},
                period=period,
                currency=currency,
                unit="pct",
                status="not_applicable",
                limitations=["Not applicable to banks/financial institutions without a traditional Cost of Goods Sold structure."],
                display_format="pct",
            )
        else:
            period_metrics["gross_profit_margin"] = _safe_ratio(
                "gross_profit_margin", gp, rev, "Gross Profit / Revenue", "gross_profit", "revenue", period, currency, "pct"
            )
        # 3. Operating profit margin
        period_metrics["operating_profit_margin"] = _safe_ratio(
            "operating_profit_margin", op_inc, rev, "Operating Income / Revenue", "operating_income", "revenue", period, currency, "pct"
        )
        # 4. Net profit margin
        period_metrics["net_profit_margin"] = _safe_ratio(
            "net_profit_margin", net_inc, rev, "Net Income / Revenue", "net_income", "revenue", period, currency, "pct"
        )
        # 5. Debt-to-equity ratio
        de_lims = (
            ["Bank/financial institution balance sheets include funding liabilities; interpret D/E alongside regulatory capital ratios."]
            if is_financial_institution
            else None
        )
        period_metrics["debt_to_equity"] = _safe_ratio(
            "debt_to_equity", tot_debt, equity, "Total Debt / Shareholder Equity", "total_debt", "shareholder_equity", period, currency, "ratio",
            extra_limitations=de_lims,
        )
        # 6. Current ratio
        if is_financial_institution and not (_is_num(curr_assets) and _is_num(curr_liab)):
            period_metrics["current_ratio"] = _metric_result(
                name="current_ratio",
                value=None,
                formula="Current Assets / Current Liabilities",
                inputs_used={"current_assets": curr_assets, "current_liabilities": curr_liab},
                period=period,
                currency=currency,
                unit="ratio",
                status="not_applicable",
                limitations=["Not applicable to banks/financial institutions with unclassified balance sheets (no Current Assets/Liabilities split)."],
                display_format="ratio",
            )
        else:
            period_metrics["current_ratio"] = _safe_ratio(
                "current_ratio", curr_assets, curr_liab, "Current Assets / Current Liabilities", "current_assets", "current_liabilities", period, currency, "ratio"
            )
        # 7. Return on equity
        period_metrics["return_on_equity"] = _safe_ratio(
            "return_on_equity",
            net_inc,
            equity,
            "Net Income / Ending Shareholder Equity",
            "net_income",
            "shareholder_equity",
            period,
            currency,
            "pct",
            extra_limitations=["Uses ending shareholder equity rather than 2-period average equity."],
        )
        # 8. Return on assets
        period_metrics["return_on_assets"] = _safe_ratio(
            "return_on_assets",
            net_inc,
            tot_assets,
            "Net Income / Ending Total Assets",
            "net_income",
            "total_assets",
            period,
            currency,
            "pct",
            extra_limitations=["Uses ending total assets rather than 2-period average assets."],
        )
        # 9. Interest coverage ratio
        period_metrics["interest_coverage"] = _safe_ratio(
            "interest_coverage",
            op_inc,
            int_exp,
            "Operating Income / abs(Interest Expense)",
            "operating_income",
            "interest_expense",
            period,
            currency,
            "ratio",
            abs_denominator=True,
        )
        # 10. Free cash flow
        if _is_num(ocf) and _is_num(capex):
            fcf_val = float(ocf) - abs(float(capex))
            period_metrics["free_cash_flow"] = _metric_result(
                name="free_cash_flow",
                value=fcf_val,
                formula="Operating Cash Flow - abs(Capital Expenditures)",
                inputs_used={"operating_cash_flow": ocf, "capital_expenditures": capex},
                period=period,
                currency=currency,
                unit=f"{currency}_raw",
                display_format="currency",
            )
        else:
            missing_fcf = [k for k, v in (("operating_cash_flow", ocf), ("capital_expenditures", capex)) if not _is_num(v)]
            period_metrics["free_cash_flow"] = _metric_result(
                name="free_cash_flow",
                value=None,
                formula="Operating Cash Flow - abs(Capital Expenditures)",
                inputs_used={"operating_cash_flow": ocf, "capital_expenditures": capex},
                period=period,
                currency=currency,
                unit=f"{currency}_raw",
                status="unavailable",
                limitations=[f"Missing required input(s): {', '.join(missing_fcf)}."],
                display_format="currency",
            )

        # 11. Debt Service Coverage Ratio (ONLY when required inputs exist)
        if _is_num(ocf) and _is_num(int_exp) and _is_num(debt_repay):
            total_debt_service = abs(float(int_exp)) + abs(float(debt_repay))
            if total_debt_service > 0:
                period_metrics["debt_service_coverage"] = _metric_result(
                    name="debt_service_coverage",
                    value=float(ocf) / total_debt_service,
                    formula="Operating Cash Flow / (abs(Interest Expense) + abs(Debt Repayment))",
                    inputs_used={
                        "operating_cash_flow": ocf,
                        "interest_expense": int_exp,
                        "debt_repayment": debt_repay,
                        "total_debt_service": total_debt_service,
                    },
                    period=period,
                    currency=currency,
                    unit="ratio",
                    display_format="ratio",
                )
            else:
                period_metrics["debt_service_coverage"] = _metric_result(
                    name="debt_service_coverage",
                    value=None,
                    formula="Operating Cash Flow / (abs(Interest Expense) + abs(Debt Repayment))",
                    inputs_used={"operating_cash_flow": ocf, "interest_expense": int_exp, "debt_repayment": debt_repay},
                    period=period,
                    currency=currency,
                    unit="ratio",
                    status="unavailable",
                    limitations=["Total debt service denominator is zero."],
                    display_format="ratio",
                )
        else:
            missing_dscr = [
                k
                for k, v in (
                    ("operating_cash_flow", ocf),
                    ("interest_expense", int_exp),
                    ("debt_repayment", debt_repay),
                )
                if not _is_num(v)
            ]
            period_metrics["debt_service_coverage"] = _metric_result(
                name="debt_service_coverage",
                value=None,
                formula="Operating Cash Flow / (abs(Interest Expense) + abs(Debt Repayment))",
                inputs_used={"operating_cash_flow": ocf, "interest_expense": int_exp, "debt_repayment": debt_repay},
                period=period,
                currency=currency,
                unit="ratio",
                status="unavailable",
                limitations=[
                    f"DSCR omitted because required input(s) are unavailable: {', '.join(missing_dscr)}."
                ],
                display_format="ratio",
            )

        metrics_by_period[period] = period_metrics

    # Historical trends (oldest -> newest)
    trends = _compute_trends(periods, statements, metrics_by_period)
    risk_indicators = _identify_risk_indicators(ticker, periods, statements, metrics_by_period, thresholds)

    return {
        "ticker": ticker,
        "company_name": company_data.get("profile", {}).get("company_name", ticker),
        "sector": profile.get("sector"),
        "industry": profile.get("industry"),
        "is_financial_institution": is_financial_institution,
        "valid": True,
        "currency": currency,
        "reporting_periods": periods,
        "latest_period": periods[0] if periods else None,
        "metrics_by_period": metrics_by_period,
        "trends": trends,
        "risk_indicators": risk_indicators,
    }


def _compute_trends(
    periods_desc: List[str],
    statements: Dict[str, Dict[str, Optional[float]]],
    metrics_by_period: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    if len(periods_desc) < 2:
        return {}
    newest = periods_desc[0]
    oldest = periods_desc[-1]
    n_years = len(periods_desc) - 1

    trends: Dict[str, Any] = {}
    # Revenue CAGR if oldest & newest > 0
    r_new = statements.get(newest, {}).get("revenue")
    r_old = statements.get(oldest, {}).get("revenue")
    if _is_num(r_new) and _is_num(r_old) and float(r_old) > 0 and float(r_new) > 0 and n_years > 0:
        cagr = (float(r_new) / float(r_old)) ** (1.0 / n_years) - 1.0
        trends["revenue_cagr"] = {
            "value": round(cagr, 4),
            "formatted_value": f"{cagr * 100:.2f}%",
            "from_period": oldest,
            "to_period": newest,
            "years": n_years,
        }

    for key in ("gross_profit_margin", "operating_profit_margin", "net_profit_margin", "debt_to_equity", "current_ratio"):
        v_new = metrics_by_period.get(newest, {}).get(key, {}).get("value")
        v_old = metrics_by_period.get(oldest, {}).get(key, {}).get("value")
        if _is_num(v_new) and _is_num(v_old):
            delta = float(v_new) - float(v_old)
            trends[key] = {
                "from_period": oldest,
                "to_period": newest,
                "start_value": round(float(v_old), 4),
                "end_value": round(float(v_new), 4),
                "delta": round(delta, 4),
                "direction": "up" if delta > 0.005 else ("down" if delta < -0.005 else "flat"),
            }
    return trends


def _identify_risk_indicators(
    ticker: str,
    periods_desc: List[str],
    statements: Dict[str, Dict[str, Optional[float]]],
    metrics_by_period: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Identify transparent, threshold-based financial risk indicators."""
    if not periods_desc:
        return []
    latest = periods_desc[0]
    latest_metrics = metrics_by_period.get(latest, {})
    latest_stmt = statements.get(latest, {})
    indicators: List[Dict[str, Any]] = []

    # 1. Increasing debt
    if len(periods_desc) >= 2:
        prev = periods_desc[1]
        d_new = latest_stmt.get("total_debt")
        d_old = statements.get(prev, {}).get("total_debt")
        if _is_num(d_new) and _is_num(d_old) and float(d_old) > 0:
            debt_chg_pct = ((float(d_new) - float(d_old)) / float(d_old)) * 100.0
            if debt_chg_pct > thresholds["total_debt_increase_pct"]:
                indicators.append(
                    {
                        "ticker": ticker,
                        "indicator": "Increasing Debt",
                        "severity": "medium",
                        "period": f"{prev} -> {latest}",
                        "metric": "total_debt_yoy_pct",
                        "observed_value": round(debt_chg_pct, 2),
                        "threshold": thresholds["total_debt_increase_pct"],
                        "explanation": f"Total debt increased by {debt_chg_pct:.1f}% YoY (above {thresholds['total_debt_increase_pct']:.0f}% threshold).",
                        "disclaimer": RISK_DISCLAIMER,
                    }
                )

    # 2. Declining revenue
    rev_g = latest_metrics.get("revenue_growth", {}).get("value")
    if _is_num(rev_g) and float(rev_g) * 100.0 < thresholds["revenue_decline_pct"]:
        indicators.append(
            {
                "ticker": ticker,
                "indicator": "Declining Revenue",
                "severity": "medium",
                "period": latest,
                "metric": "revenue_growth",
                "observed_value": round(float(rev_g) * 100.0, 2),
                "threshold": thresholds["revenue_decline_pct"],
                "explanation": f"YoY revenue contracted by {float(rev_g) * 100.0:.2f}% in {latest}.",
                "disclaimer": RISK_DISCLAIMER,
            }
        )

    # 3. Negative cash flow
    fcf_val = latest_metrics.get("free_cash_flow", {}).get("value")
    ocf_val = latest_stmt.get("operating_cash_flow")
    if _is_num(fcf_val) and float(fcf_val) < 0:
        indicators.append(
            {
                "ticker": ticker,
                "indicator": "Negative Free Cash Flow",
                "severity": "high" if (_is_num(ocf_val) and float(ocf_val) < 0) else "medium",
                "period": latest,
                "metric": "free_cash_flow",
                "observed_value": round(float(fcf_val), 2),
                "threshold": 0.0,
                "explanation": f"Free cash flow was negative ({latest_metrics['free_cash_flow']['formatted_value']}) in {latest}.",
                "disclaimer": RISK_DISCLAIMER,
            }
        )

    # 4. Declining profitability (operating or net margin drop > threshold bps)
    if len(periods_desc) >= 2:
        prev = periods_desc[1]
        for m_key, label in (("operating_profit_margin", "Operating Margin"), ("net_profit_margin", "Net Margin")):
            m_new = latest_metrics.get(m_key, {}).get("value")
            m_old = metrics_by_period.get(prev, {}).get(m_key, {}).get("value")
            if _is_num(m_new) and _is_num(m_old):
                drop_bps = (float(m_old) - float(m_new)) * 10000.0
                if drop_bps > thresholds["margin_decline_bps"]:
                    indicators.append(
                        {
                            "ticker": ticker,
                            "indicator": f"Declining Profitability ({label})",
                            "severity": "medium",
                            "period": f"{prev} -> {latest}",
                            "metric": m_key,
                            "observed_value": round(drop_bps, 1),
                            "threshold": thresholds["margin_decline_bps"],
                            "explanation": f"{label} declined by {drop_bps:.0f} bps YoY (from {float(m_old)*100:.2f}% to {float(m_new)*100:.2f}%).",
                            "disclaimer": RISK_DISCLAIMER,
                        }
                    )

    # 5. Poor liquidity
    curr_r = latest_metrics.get("current_ratio", {}).get("value")
    if _is_num(curr_r):
        cr = float(curr_r)
        if cr < thresholds["current_ratio_warning"]:
            indicators.append(
                {
                    "ticker": ticker,
                    "indicator": "Poor Liquidity",
                    "severity": "high",
                    "period": latest,
                    "metric": "current_ratio",
                    "observed_value": round(cr, 2),
                    "threshold": thresholds["current_ratio_warning"],
                    "explanation": f"Current ratio of {cr:.2f}x is below {thresholds['current_ratio_warning']:.2f}x warning threshold.",
                    "disclaimer": RISK_DISCLAIMER,
                }
            )
        elif cr < thresholds["current_ratio_watch"]:
            indicators.append(
                {
                    "ticker": ticker,
                    "indicator": "Tight Liquidity Watch",
                    "severity": "low",
                    "period": latest,
                    "metric": "current_ratio",
                    "observed_value": round(cr, 2),
                    "threshold": thresholds["current_ratio_watch"],
                    "explanation": f"Current ratio of {cr:.2f}x is below {thresholds['current_ratio_watch']:.2f}x watch threshold.",
                    "disclaimer": RISK_DISCLAIMER,
                }
            )

    # 6. Low interest coverage
    icr = latest_metrics.get("interest_coverage", {}).get("value")
    if _is_num(icr):
        icr_f = float(icr)
        if icr_f < thresholds["interest_coverage_warning"]:
            indicators.append(
                {
                    "ticker": ticker,
                    "indicator": "Low Interest Coverage",
                    "severity": "high",
                    "period": latest,
                    "metric": "interest_coverage",
                    "observed_value": round(icr_f, 2),
                    "threshold": thresholds["interest_coverage_warning"],
                    "explanation": f"Interest coverage of {icr_f:.2f}x is below {thresholds['interest_coverage_warning']:.2f}x warning threshold.",
                    "disclaimer": RISK_DISCLAIMER,
                }
            )
        elif icr_f < thresholds["interest_coverage_watch"]:
            indicators.append(
                {
                    "ticker": ticker,
                    "indicator": "Moderate Interest Coverage Watch",
                    "severity": "low",
                    "period": latest,
                    "metric": "interest_coverage",
                    "observed_value": round(icr_f, 2),
                    "threshold": thresholds["interest_coverage_watch"],
                    "explanation": f"Interest coverage of {icr_f:.2f}x is below {thresholds['interest_coverage_watch']:.2f}x watch threshold.",
                    "disclaimer": RISK_DISCLAIMER,
                }
            )

    return indicators


def run_financial_calculation_tool(
    financial_data_by_ticker: Dict[str, Dict[str, Any]],
    requested_metrics: Optional[Sequence[str]] = None,
    risk_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run deterministic calculations and multi-company comparison across retrieved financial data."""
    if not financial_data_by_ticker:
        return {
            "status": "error",
            "error": "No financial data provided to Financial Calculation Tool.",
            "companies": {},
        }

    per_company: Dict[str, Any] = {}
    currencies: Dict[str, str] = {}
    latest_periods: Dict[str, str] = {}

    METRIC_ALIASES = {
        "gross_margin": "gross_profit_margin",
        "operating_margin": "operating_profit_margin",
        "net_margin": "net_profit_margin",
        "roe": "return_on_equity",
        "roa": "return_on_assets",
        "fcf": "free_cash_flow",
        "dscr": "debt_service_coverage",
        "debt_to_equity_ratio": "debt_to_equity",
        "interest_coverage_ratio": "interest_coverage",
    }
    normalized_req = None
    if requested_metrics:
        normalized_req = {
            METRIC_ALIASES.get(m.strip().lower(), m.strip().lower())
            for m in requested_metrics
            if m and m.strip()
        }

    for ticker, cdata in financial_data_by_ticker.items():
        calc = calculate_company_metrics(cdata, risk_thresholds=risk_thresholds)
        if normalized_req:
            for p_str, p_metrics in calc.get("metrics_by_period", {}).items():
                filtered = {k: v for k, v in p_metrics.items() if k in normalized_req}
                if filtered:
                    calc["metrics_by_period"][p_str] = filtered
        per_company[ticker] = calc
        if calc.get("valid"):
            currencies[ticker] = calc.get("currency", "USD")
            if calc.get("latest_period"):
                latest_periods[ticker] = calc["latest_period"]

    # Cross-company compatibility checks & comparison table
    compatibility_warnings: List[str] = []
    unique_currencies = sorted(set(currencies.values()))
    if len(unique_currencies) > 1:
        compatibility_warnings.append(
            f"Currency mismatch across companies ({currencies}); absolute currency values (e.g., Free Cash Flow) are not directly comparable without FX conversion."
        )

    unique_month_days = {p[5:] for p in latest_periods.values() if len(p) >= 10}
    if len(unique_month_days) > 1:
        compatibility_warnings.append(
            f"Fiscal year-end dates differ across companies ({latest_periods}); period-over-period comparisons reflect each company's own fiscal calendar."
        )

    # Build side-by-side latest period comparison matrix using Pandas
    comparison_rows: List[Dict[str, Any]] = []
    valid_tickers = [t for t, c in per_company.items() if c.get("valid")]
    if len(valid_tickers) >= 2:
        all_metric_names = [
            "revenue_growth",
            "gross_profit_margin",
            "operating_profit_margin",
            "net_profit_margin",
            "debt_to_equity",
            "current_ratio",
            "return_on_equity",
            "return_on_assets",
            "interest_coverage",
            "free_cash_flow",
            "debt_service_coverage",
        ]
        if normalized_req:
            matched_names = [m for m in all_metric_names if m in normalized_req]
            if matched_names:
                all_metric_names = matched_names

        for m_name in all_metric_names:
            row: Dict[str, Any] = {"metric": m_name}
            for tk in valid_tickers:
                lp = per_company[tk].get("latest_period")
                m_obj = per_company[tk].get("metrics_by_period", {}).get(lp, {}).get(m_name, {})
                row[tk] = m_obj.get("formatted_value", "N/A")
                row[f"{tk}_raw"] = m_obj.get("value")
            comparison_rows.append(row)

    # Sanity validation via Pandas DataFrame construction
    comparison_df_records = pd.DataFrame(comparison_rows).to_dict(orient="records") if comparison_rows else []

    return {
        "status": "ok" if valid_tickers else "error",
        "companies": per_company,
        "comparison_table": comparison_df_records,
        "currencies": currencies,
        "latest_periods": latest_periods,
        "compatibility_warnings": compatibility_warnings,
        "disclaimer": RISK_DISCLAIMER,
    }
