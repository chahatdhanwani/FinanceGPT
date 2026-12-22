"""Plotly financial charts for FinSight."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go


def build_revenue_profit_chart(ticker: str, statements_by_period: Dict[str, Dict[str, Any]], currency: str = "USD") -> go.Figure:
    periods = sorted(statements_by_period.keys())
    revs = [(statements_by_period[p].get("revenue") or 0) / 1e9 for p in periods]
    op_inc = [(statements_by_period[p].get("operating_income") or 0) / 1e9 for p in periods]
    net_inc = [(statements_by_period[p].get("net_income") or 0) / 1e9 for p in periods]

    fig = go.Figure(
        data=[
            go.Bar(name="Revenue", x=periods, y=revs, marker_color="#1E3A8A"),
            go.Bar(name="Operating Income", x=periods, y=op_inc, marker_color="#3B82F6"),
            go.Bar(name="Net Income", x=periods, y=net_inc, marker_color="#10B981"),
        ]
    )
    fig.update_layout(
        title=dict(text=f"{ticker} — Historical Revenue & Profitability ({currency} Billions)", y=0.96),
        barmode="group",
        template="plotly_white",
        height=370,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def build_margins_chart(ticker: str, metrics_by_period: Dict[str, Dict[str, Any]]) -> go.Figure:
    periods = sorted(metrics_by_period.keys())
    gross = [(metrics_by_period[p].get("gross_profit_margin", {}).get("value") or 0) * 100 for p in periods]
    op_m = [(metrics_by_period[p].get("operating_profit_margin", {}).get("value") or 0) * 100 for p in periods]
    net_m = [(metrics_by_period[p].get("net_profit_margin", {}).get("value") or 0) * 100 for p in periods]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=periods, y=gross, mode="lines+markers", name="Gross Margin %", line=dict(color="#1E3A8A", width=2.5)))
    fig.add_trace(go.Scatter(x=periods, y=op_m, mode="lines+markers", name="Operating Margin %", line=dict(color="#0284C7", width=2.5)))
    fig.add_trace(go.Scatter(x=periods, y=net_m, mode="lines+markers", name="Net Margin %", line=dict(color="#10B981", width=2.5)))
    fig.update_layout(
        title=dict(text=f"{ticker} — Margin Trends (%)", y=0.96),
        template="plotly_white",
        height=370,
        yaxis_title="%",
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def build_price_history_chart(ticker: str, price_history: List[Dict[str, Any]], currency: str = "USD") -> go.Figure:
    dates = [pt["date"] for pt in price_history]
    closes = [pt["close"] for pt in price_history]
    fig = go.Figure(
        data=[go.Scatter(x=dates, y=closes, mode="lines", name=f"{ticker} Close", line=dict(color="#2563EB", width=2))]
    )
    fig.update_layout(
        title=f"{ticker} — 3-Year Historical Weekly Close ({currency})",
        template="plotly_white",
        height=330,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def build_comparison_chart(comparison_table: List[Dict[str, Any]], tickers: List[str]) -> go.Figure:
    target_metrics = ["gross_profit_margin", "operating_profit_margin", "net_profit_margin", "return_on_equity", "current_ratio", "debt_to_equity"]
    rows = [r for r in comparison_table if r.get("metric") in target_metrics]
    fig = go.Figure()
    palette = ["#1E3A8A", "#0D9488", "#D97706", "#7C3AED"]
    for idx, tk in enumerate(tickers):
        vals = []
        for r in rows:
            raw = r.get(f"{tk}_raw")
            if raw is None:
                vals.append(0.0)
            elif r["metric"] in ("gross_profit_margin", "operating_profit_margin", "net_profit_margin", "return_on_equity"):
                vals.append(round(float(raw) * 100, 2))
            else:
                vals.append(round(float(raw), 2))
        fig.add_trace(
            go.Bar(
                name=tk,
                x=[r["metric"].replace("_", " ").title() for r in rows],
                y=vals,
                marker_color=palette[idx % len(palette)],
            )
        )
    fig.update_layout(
        title="Multi-Company Key Metrics Comparison (% for Margins/ROE, x for Ratios)",
        barmode="group",
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig
