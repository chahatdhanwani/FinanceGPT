"""Plotly financial charts for FinSight with clean spacing and non-overlapping legends."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_revenue_profit_chart(ticker: str, statements_by_period: Dict[str, Dict[str, Any]], currency: str = "USD") -> go.Figure:
    periods = sorted(statements_by_period.keys())
    revs = [(statements_by_period[p].get("revenue") or 0) / 1e9 for p in periods]
    op_inc = [(statements_by_period[p].get("operating_income") or 0) / 1e9 for p in periods]
    net_inc = [(statements_by_period[p].get("net_income") or 0) / 1e9 for p in periods]

    fig = go.Figure(
        data=[
            go.Bar(name="Revenue", x=periods, y=revs, marker_color="#0F172A"),
            go.Bar(name="Operating Income", x=periods, y=op_inc, marker_color="#3B82F6"),
            go.Bar(name="Net Income", x=periods, y=net_inc, marker_color="#10B981"),
        ]
    )
    fig.update_layout(
        title=dict(text=f"{ticker} — Revenue & Profitability ({currency} Billions, Annual)", x=0, font=dict(size=14)),
        barmode="group",
        template="plotly_white",
        height=340,
        yaxis_title=f"{currency} Billions",
        xaxis_title="Fiscal Period",
        margin=dict(l=16, r=16, t=52, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig


def build_margins_chart(ticker: str, metrics_by_period: Dict[str, Dict[str, Any]]) -> go.Figure:
    periods = sorted(metrics_by_period.keys())
    gross = [(metrics_by_period[p].get("gross_profit_margin", {}).get("value") or 0) * 100 for p in periods]
    op_m = [(metrics_by_period[p].get("operating_profit_margin", {}).get("value") or 0) * 100 for p in periods]
    net_m = [(metrics_by_period[p].get("net_profit_margin", {}).get("value") or 0) * 100 for p in periods]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=periods, y=gross, mode="lines+markers", name="Gross Margin %", line=dict(color="#0F172A", width=2.5)))
    fig.add_trace(go.Scatter(x=periods, y=op_m, mode="lines+markers", name="Operating Margin %", line=dict(color="#0284C7", width=2.5)))
    fig.add_trace(go.Scatter(x=periods, y=net_m, mode="lines+markers", name="Net Margin %", line=dict(color="#10B981", width=2.5)))
    fig.update_layout(
        title=dict(text=f"{ticker} — Profitability Margin Trends (%, Annual)", x=0, font=dict(size=14)),
        template="plotly_white",
        height=340,
        yaxis_title="Margin (%)",
        xaxis_title="Fiscal Period",
        margin=dict(l=16, r=16, t=52, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig


def build_price_history_chart(ticker: str, price_history: List[Dict[str, Any]], currency: str = "USD") -> go.Figure:
    dates = [str(pt["date"])[:10] for pt in price_history]
    closes = [pt["close"] for pt in price_history]
    fig = go.Figure(
        data=[go.Scatter(x=dates, y=closes, mode="lines", name=f"{ticker} Close", line=dict(color="#2563EB", width=2))]
    )
    fig.update_layout(
        title=dict(text=f"{ticker} — 3-Year Weekly Close Price ({currency})", x=0, font=dict(size=14)),
        template="plotly_white",
        height=320,
        yaxis_title=f"Price ({currency})",
        xaxis=dict(title="Date", type="date", tickformat="%b %Y"),
        margin=dict(l=16, r=16, t=48, b=40),
    )
    return fig


def build_comparison_chart(comparison_table: List[Dict[str, Any]], tickers: List[str]) -> go.Figure:
    pct_metrics = ["gross_profit_margin", "operating_profit_margin", "net_profit_margin", "return_on_equity"]
    mult_metrics = ["current_ratio", "debt_to_equity"]
    pct_rows = [r for r in comparison_table if r.get("metric") in pct_metrics]
    mult_rows = [r for r in comparison_table if r.get("metric") in mult_metrics]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Profitability & Returns (%)", "Liquidity & Leverage (x)"),
        horizontal_spacing=0.14,
    )
    palette = ["#0F172A", "#0D9488", "#D97706", "#7C3AED"]
    for idx, tk in enumerate(tickers):
        color = palette[idx % len(palette)]
        pct_vals = [round(float(r[f"{tk}_raw"]) * 100, 2) if r.get(f"{tk}_raw") is not None else 0.0 for r in pct_rows]
        mult_vals = [round(float(r[f"{tk}_raw"]), 2) if r.get(f"{tk}_raw") is not None else 0.0 for r in mult_rows]
        if pct_rows:
            fig.add_trace(
                go.Bar(
                    name=tk,
                    legendgroup=tk,
                    x=[r["metric"].replace("_", " ").title() for r in pct_rows],
                    y=pct_vals,
                    marker_color=color,
                ),
                row=1,
                col=1,
            )
        if mult_rows:
            fig.add_trace(
                go.Bar(
                    name=tk,
                    legendgroup=tk,
                    showlegend=not bool(pct_rows),
                    x=[r["metric"].replace("_", " ").title() for r in mult_rows],
                    y=mult_vals,
                    marker_color=color,
                ),
                row=1,
                col=2,
            )
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="Multiple (x)", row=1, col=2)
    fig.update_layout(
        barmode="group",
        template="plotly_white",
        height=350,
        margin=dict(l=16, r=16, t=48, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig
