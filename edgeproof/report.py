"""Exports of a validation run: the summary, the gate table, the trades and a
self-contained HTML report. Shared by the command line and the dashboard."""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

#: Engine bookkeeping columns that mean nothing outside the engine.
INTERNAL_COLUMNS = ("fill_idx", "end_idx", "ref", "is_limit")


def trades_frame(res) -> pd.DataFrame:
    """The trade list without the engine's internal columns."""
    return res.trades.drop(columns=[c for c in INTERNAL_COLUMNS if c in res.trades])


def gates_frame(res) -> pd.DataFrame:
    return pd.DataFrame([asdict(g) for g in res.gates],
                        columns=["key", "name", "passed", "value", "rule", "why"])


def _clean(v):
    """JSON-safe: numpy scalars become Python ones, NaN and inf become null."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def summary(res, strategy: str, timeframe: str, accounts: dict, markets: dict) -> dict:
    from . import __version__

    return _clean({
        "edgeproof": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": res.verdict,
        "reasons": res.reasons,
        "notes": res.notes,
        "strategy": strategy,
        "timeframe": timeframe,
        "trades": len(res.trades),
        "mean_r": float(res.mean_r) if len(res.trades) else None,
        "gates": {g.key: g.passed for g in res.gates},
        "gate_values": {g.key: g.value for g in res.gates},
        "probes": res.probes,
        "holdout_start": res.holdout_start.isoformat() if res.holdout_start is not None else None,
        "accounts": {s: a.stats for s, a in accounts.items()},
        "markets": {s: m.as_dict() for s, m in markets.items()},
    })


def summary_json(res, strategy: str, timeframe: str, accounts: dict, markets: dict) -> str:
    return json.dumps(summary(res, strategy, timeframe, accounts, markets), indent=2, default=str)


# ---------------------------------------------------------------- HTML
def _fmt(v, spec: str, dash: str = "-") -> str:
    try:
        return format(v, spec) if v is not None and np.isfinite(v) else dash
    except (TypeError, ValueError):
        return dash


def _account_rows(accounts: dict) -> str:
    rows = []
    for s, a in accounts.items():
        st = a.stats
        lev = _fmt(st.get("max_leverage_needed"), ".0f")
        rows.append(
            f"<tr><td>{html.escape(str(s))}</td>"
            f"<td class='num'>{_fmt(st['final_equity'], ',.0f')}</td>"
            f"<td class='num'>{_fmt(st['return_pct'], '+.1f')}%</td>"
            f"<td class='num'>{_fmt(st['max_drawdown_pct'], '.1f')}%</td>"
            f"<td class='num'>{st['trades_taken']:,} / {st['trades_signalled']:,}</td>"
            f"<td class='num'>{_fmt(st['profit_factor'], '.2f')}</td>"
            f"<td class='num'>1:{lev} <span class='why'>(broker 1:"
            f"{_fmt(st['broker_leverage'], '.0f')})</span></td></tr>")
    return ("<table><thead><tr><th>Account</th><th>Final equity</th><th>Return</th>"
            "<th>Max drawdown</th><th>Taken / signalled</th><th>Profit factor</th>"
            "<th>Leverage needed</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _market_rows(markets: dict) -> str:
    keys = ["spread", "commission_per_lot", "slippage", "swap_long", "swap_short",
            "contract_size", "leverage", "min_lot", "lot_step", "max_lot",
            "quote_to_account", "price_is", "use_file_spread"]

    def cell(v) -> str:
        text = v if isinstance(v, str) else ("yes" if v else "no") if isinstance(v, bool) \
            else format(v, "g")
        return f"<td class='num'>{html.escape(text)}</td>"

    head = "".join(f"<th>{k.replace('_', ' ')}</th>" for k in keys)
    body = "".join(f"<tr><td>{html.escape(str(s))}</td>"
                   + "".join(cell(getattr(m, k)) for k in keys) + "</tr>"
                   for s, m in markets.items())
    return (f"<div class='scroll'><table><thead><tr><th>Symbol</th>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div>")


def html_report(res, accounts: dict, strategy: str, timeframe: str,
                markets: dict | None = None) -> str:
    """A single HTML page with the verdict, every gate, the account results and
    the charts. Needs plotly; the charts load plotly.js from its CDN."""
    from . import __version__, plots

    figs = [plots.control_hist(res.control_means, res.mean_r),
            plots.cumulative_r(res.trades, res.detrended, res.holdout_start),
            plots.r_hist(res.trades)]
    delay = res.probes.get("delay") or {}
    if delay:
        figs.append(plots.bars(["on time"] + [f"+{k} bar" for k in delay],
                               [res.mean_r] + list(delay.values()), "Entering late"))
    if res.probes.get("params"):
        figs.append(plots.param_check(res.probes["params"], res.mean_r,
                                      res.probes.get("param_nudge")))
    if len(res.yearly):
        y = res.yearly.reset_index()
        figs.append(plots.bars([str(v) for v in y["year"]], list(y["mean_r"]), "By calendar year"))
    figs += [plots.equity(a.equity, f"{s} - account equity") for s, a in accounts.items()]
    parts = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
             for i, f in enumerate(figs)]

    color = plots.VERDICT_COLORS.get(res.verdict, plots.SLATE)

    def chip(g) -> tuple[str, str]:
        return ("y", "PASS") if g.passed else (("na", "N/A") if g.passed is None else ("n", "FAIL"))

    gates = "".join(
        f"<tr><td class='{chip(g)[0]} mono'>{chip(g)[1]}</td>"
        f"<td><b>{html.escape(g.name)}</b><br><span class='why'>{html.escape(g.why)}</span></td>"
        f"<td class='num'>{html.escape(g.value)}<br><span class='why'>{html.escape(g.rule)}</span>"
        f"</td></tr>" for g in res.gates)
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in res.reasons)
    notes = ("<ul class='notes'>" + "".join(f"<li>{html.escape(n)}</li>" for n in res.notes)
             + "</ul>") if res.notes else ""
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    settings = (f"<h2>Broker settings</h2>{_market_rows(markets)}" if markets else "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>edgeproof report</title>
<style>
:root {{ --ink:#1B2430; --muted:#5B6774; --line:#E3E7EB; --bg:#F7F8F9; }}
body {{ background:var(--bg); color:var(--ink); margin:0;
  font-family:'IBM Plex Sans','Segoe UI',system-ui,sans-serif; }}
main {{ max-width:1080px; margin:0 auto; padding:28px 16px 64px; }}
h1 {{ font-size:1.6rem; letter-spacing:-.02em; margin:0 0 4px; }}
h2 {{ font-size:1.05rem; margin:28px 0 10px; }}
.sub {{ color:var(--muted); margin:0 0 18px; }}
.verdict {{ border-left:6px solid {color}; background:#fff; border-radius:8px; padding:14px 18px; margin-bottom:20px; }}
.verdict .v {{ font-family:'IBM Plex Mono',ui-monospace,monospace; font-size:1.4rem; color:{color}; }}
table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:8px; overflow:hidden; }}
th {{ text-align:left; font-weight:600; font-size:.8rem; color:var(--muted); padding:8px 12px;
  border-bottom:1px solid var(--line); white-space:nowrap; }}
td {{ border-bottom:1px solid var(--line); padding:10px 12px; vertical-align:top; }}
td.y {{ color:#1E7A4C; }} td.n {{ color:#B3261E; }} td.na {{ color:var(--muted); }}
.mono {{ font-family:'IBM Plex Mono',ui-monospace,monospace; width:4.5em; }}
.num {{ font-family:'IBM Plex Mono',ui-monospace,monospace; font-variant-numeric:tabular-nums; }}
.why {{ color:var(--muted); font-size:.88rem; }}
.notes {{ color:var(--muted); }}
.scroll {{ overflow-x:auto; }}
.fig {{ background:#fff; border-radius:8px; padding:8px; margin-top:16px; overflow-x:auto; }}
footer {{ color:var(--muted); font-size:.82rem; margin-top:32px; }}
</style></head><body><main>
<h1>edgeproof report</h1>
<p class="sub">{html.escape(strategy)} on {html.escape(timeframe)} &middot; {len(res.trades):,} trades
&middot; {when}</p>
<div class="verdict"><div class="v">{html.escape(res.verdict)}</div><ul>{reasons}</ul></div>
{notes}
<h2>Gates</h2>
<table>{gates}</table>
<h2>Accounts</h2>
{_account_rows(accounts)}
{''.join(f'<div class="fig">{p}</div>' for p in parts)}
{settings}
<footer>edgeproof {html.escape(__version__)}. A research tool, not financial advice. A PASS means
the result is unlikely to be one of the known mechanical illusions - not that it will keep working.</footer>
</main></body></html>"""
