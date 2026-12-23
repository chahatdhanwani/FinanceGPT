"""Plotly financial charts for FinSight with clean spacing and non-overlapping legends."""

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
    target_metrics = ["gross_profit_margin", "operating_profit_margin", "net_profit_margin", "return_on_equity", "current_ratio", "debt_to_equity"]
    rows = [r for r in comparison_table if r.get("metric") in target_metrics]
    fig = go.Figure()
    palette = ["#0F172A", "#0D9488", "#D97706", "#7C3AED"]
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
        title=dict(text="Key Metrics Comparison (% Margins/ROE, x Ratios)", x=0, font=dict(size=14)),
        barmode="group",
        template="plotly_white",
        height=340,
        margin=dict(l=16, r=16, t=52, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig
