"""Plotly figures shared by the dashboard and the HTML report."""

from __future__ import annotations

import numpy as np
import pandas as pd

INK = "#2B4C6F"        # the strategy
INK_SOFT = "#8FA6BF"
SLATE = "#9AA3AD"      # controls, references
GRID = "#E3E7EB"
TEXT = "#1B2430"
PASS = "#1E7A4C"
WARN = "#B7791F"
FAIL = "#B3261E"
VERDICT_COLORS = {"PASS": PASS, "FRAGILE": WARN, "FAIL": FAIL, "NOT ENOUGH TRADES": SLATE}


def _layout(fig, title: str = "", height: int = 340, yaxis: str = ""):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=TEXT)),
        height=height, margin=dict(l=8, r=8, t=40 if title else 10, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color=TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor="#C9CFD6",
                     title_text=yaxis, title_font=dict(size=11))
    return fig


def equity(eq: pd.Series, title: str = "Account equity"):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    peak = eq.cummax()
    dd = (eq / peak - 1) * 100
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Equity",
                             line=dict(color=INK, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=eq.index, y=peak.values, mode="lines", name="High-water mark",
                             line=dict(color=SLATE, width=1, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, mode="lines", name="Drawdown %",
                             fill="tozeroy", line=dict(color=FAIL, width=1),
                             fillcolor="rgba(179,38,30,0.12)"), 2, 1)
    _layout(fig, title, height=430)
    fig.update_yaxes(title_text="Equity", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    return fig


def cumulative_r(trades: pd.DataFrame, detrended: pd.DataFrame | None = None,
                 holdout_start=None, title: str = "Cumulative R"):
    import plotly.graph_objects as go

    fig = go.Figure()
    if len(trades):
        t = trades.sort_values("exit_time")
        fig.add_trace(go.Scatter(x=t["exit_time"], y=t["r"].cumsum(), mode="lines",
                                 name="As traded", line=dict(color=INK, width=2)))
    if detrended is not None and len(detrended):
        d = detrended.sort_values("exit_time")
        fig.add_trace(go.Scatter(x=d["exit_time"], y=d["r"].cumsum(), mode="lines",
                                 name="Trend removed", line=dict(color=INK_SOFT, width=2, dash="dash")))
    if holdout_start is not None and len(trades):
        fig.add_vrect(x0=holdout_start, x1=trades["exit_time"].max(),
                      fillcolor="rgba(43,76,111,0.07)", line_width=0,
                      annotation_text="holdout", annotation_position="top left",
                      annotation_font=dict(size=11, color=INK))
    return _layout(fig, title, yaxis="R")


def control_hist(control_means: np.ndarray, strategy_mean: float,
                 title: str = "Strategy vs coin-flip controls"):
    import plotly.graph_objects as go

    fig = go.Figure()
    if len(control_means):
        fig.add_trace(go.Histogram(x=control_means, name="Random-direction controls",
                                   marker_color=SLATE, opacity=0.85, nbinsx=20))
    fig.add_vline(x=strategy_mean, line=dict(color=INK, width=3),
                  annotation_text=f"strategy {strategy_mean:+.3f} R",
                  annotation_position="top", annotation_font=dict(color=INK))
    fig.update_layout(bargap=0.05, showlegend=False, hovermode="closest")
    return _layout(fig, title, height=300, yaxis="draws")


def r_hist(trades: pd.DataFrame, title: str = "Distribution of trade results"):
    import plotly.graph_objects as go

    fig = go.Figure()
    if len(trades):
        r = trades["r"].clip(-3, 6)
        fig.add_trace(go.Histogram(x=r[r > 0], name="Winners", marker_color=PASS,
                                   opacity=0.8, xbins=dict(size=0.1)))
        fig.add_trace(go.Histogram(x=r[r <= 0], name="Losers", marker_color=FAIL,
                                   opacity=0.8, xbins=dict(size=0.1)))
    fig.update_layout(barmode="overlay", hovermode="closest")
    return _layout(fig, title, height=300, yaxis="trades")


def bars(labels: list[str], values: list[float], title: str, ref: float | None = None,
         yaxis: str = "R per trade"):
    import plotly.graph_objects as go

    colors = [INK if (v is not None and np.isfinite(v) and v > 0) else FAIL for v in values]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors,
                           text=[f"{v:+.3f}" if v is not None and np.isfinite(v) else "-"
                                 for v in values],
                           textposition="outside", cliponaxis=False))
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color=SLATE, dash="dot"))
    fig.update_layout(showlegend=False, hovermode="closest")
    # labels like "2022" would otherwise become a numeric axis (2,021.6 ... 2,022.4)
    fig.update_xaxes(type="category")
    return _layout(fig, title, height=300, yaxis=yaxis)


def param_check(rows: list[dict], base: float, frac: float | None = None):
    """The parameter check: the result as set, then with each setting nudged.
    A real effect is a broad hill - the bars stay near the dotted line."""
    labels = ["as set"] + [f"{x['param']} {x['value']:g}" for x in rows]
    values = [base] + [x["mean_r"] for x in rows]
    title = f"Each setting moved {frac:.0%} either way" if frac else "Each setting nudged"
    return bars(labels, values, title, ref=base)


def price(bars_df: pd.DataFrame, title: str = "", max_points: int = 3000):
    import plotly.graph_objects as go

    s = bars_df["close"]
    if len(s) > max_points:
        s = s.iloc[:: max(1, len(s) // max_points)]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=INK, width=1.4),
                               name="close"))
    fig.update_layout(showlegend=False)
    return _layout(fig, title, height=260, yaxis="price")
