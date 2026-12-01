"""Put money on the trades: position sizing, leverage, margin and the equity curve.

The validation suite works in R (multiples of the stop distance) because that
is scale-free and comparable across markets. This module answers the separate,
practical question: what would this have done to an actual account at your
broker?

Leverage does not change what a trade earns in R. What it does is CAP how large
a position you are allowed to open: margin = notional / leverage, and a trade
whose risk-based size needs more margin than you have is cut down to what fits.
Minimum lot sizes work the other way - a tight stop on a small account can need
less than the broker's minimum lot, and the trade either has to be skipped or
taken over-sized. Both are counted and reported, because on a small account
they decide more than the strategy does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .market import MarketSpec


@dataclass
class AccountConfig:
    balance: float = 10_000.0
    #: "risk_pct" sizes each trade so the stop costs ``risk_pct`` of equity;
    #: "fixed_lots" trades ``lots`` every time.
    sizing: str = "risk_pct"
    risk_pct: float = 1.0
    lots: float = 0.10
    #: When risk sizing asks for less than the minimum lot: "skip" or "round_up".
    min_lot_policy: str = "skip"
    #: Largest share of equity one position may tie up as margin.
    max_margin_pct: float = 100.0
    #: Stop trading if equity falls to this % of the starting balance.
    stop_out_pct: float = 0.0


@dataclass
class AccountResult:
    ledger: pd.DataFrame
    equity: pd.Series
    stats: dict = field(default_factory=dict)


def _floor_step(x: float, step: float) -> float:
    if step <= 0:
        return x
    return math.floor(x / step + 1e-9) * step


def simulate(trades: pd.DataFrame, market: MarketSpec, cfg: AccountConfig) -> AccountResult:
    """Walk the trades in time order on a single account."""
    cols = ["entry_time", "exit_time", "direction", "r", "status", "lots", "wanted_lots",
            "risk", "margin", "leverage_needed", "pnl", "worst_open_pnl", "equity"]
    if trades is None or not len(trades):
        eq = pd.Series([cfg.balance], index=pd.DatetimeIndex([pd.Timestamp.now(tz="UTC")]))
        return AccountResult(pd.DataFrame(columns=cols), eq, _stats(pd.DataFrame(columns=cols),
                                                                  eq, cfg, market))
    tr = trades.sort_values("entry_time").reset_index(drop=True)
    conv = market.quote_to_account
    unit_value = market.contract_size * conv          # account currency per price unit per lot
    equity = cfg.balance
    floor_equity = cfg.balance * cfg.stop_out_pct / 100.0
    rows = []
    blown = False
    for t in tr.itertuples(index=False):
        if blown:
            rows.append(dict(entry_time=t.entry_time, exit_time=t.exit_time, direction=t.direction,
                             r=t.r, status="not taken (account stopped out)", lots=0.0,
                             wanted_lots=0.0, risk=0.0, margin=0.0, leverage_needed=np.nan,
                             pnl=0.0, worst_open_pnl=0.0, equity=equity))
            continue
        risk_per_lot = t.stop_dist * unit_value
        if cfg.sizing == "fixed_lots":
            wanted = cfg.lots
        else:
            wanted = (equity * cfg.risk_pct / 100.0) / risk_per_lot if risk_per_lot > 0 else 0.0
        notional_per_lot = abs(t.entry) * unit_value
        lev_needed = wanted * notional_per_lot / equity if equity > 0 else np.inf
        max_by_margin = (equity * cfg.max_margin_pct / 100.0 * market.leverage / notional_per_lot
                         if notional_per_lot > 0 else np.inf)
        lots = _floor_step(min(wanted, max_by_margin, market.max_lot), market.lot_step)
        status = "taken"
        if lots + 1e-12 < _floor_step(min(wanted, market.max_lot), market.lot_step):
            status = "cut to fit leverage"
        elif wanted > market.max_lot:
            status = "cut to max lot"
        if lots + 1e-12 < market.min_lot:
            if cfg.min_lot_policy == "round_up" and market.min_lot <= max_by_margin:
                lots = market.min_lot
                status = "rounded up to min lot"
            else:
                status = ("skipped: below min lot" if market.min_lot <= max_by_margin
                          else "skipped: not enough margin")
                lots = 0.0
        pnl = t.r * t.stop_dist * lots * unit_value
        worst = min(0.0, t.mae_r) * t.stop_dist * lots * unit_value if "mae_r" in tr else 0.0
        margin = lots * notional_per_lot / market.leverage
        rows.append(dict(entry_time=t.entry_time, exit_time=t.exit_time, direction=t.direction,
                         r=t.r, status=status, lots=lots, wanted_lots=wanted,
                         risk=lots * risk_per_lot, margin=margin, leverage_needed=lev_needed,
                         pnl=pnl, worst_open_pnl=worst, equity=equity + pnl))
        equity += pnl
        if equity <= floor_equity or equity <= 0:
            blown = True
    ledger = pd.DataFrame(rows, columns=cols)
    taken = ledger[ledger["lots"] > 0]
    eq = pd.concat([pd.Series([cfg.balance], index=[tr["entry_time"].iloc[0]]),
                    pd.Series(taken["equity"].to_numpy(), index=taken["exit_time"])])
    eq = eq[~eq.index.duplicated(keep="last")].sort_index()
    return AccountResult(ledger, eq, _stats(ledger, eq, cfg, market))


def _stats(ledger: pd.DataFrame, eq: pd.Series, cfg: AccountConfig, market: MarketSpec) -> dict:
    taken = ledger[ledger["lots"] > 0] if len(ledger) else ledger
    start = cfg.balance
    final = float(eq.iloc[-1]) if len(eq) else start
    peak = eq.cummax()
    dd = (eq - peak)
    # max(0.0, ...) so an account that never fell reads 0.0, not -0.0
    max_dd = max(0.0, float(-dd.min())) if len(dd) else 0.0
    max_dd_pct = max(0.0, float((-(dd / peak)).max() * 100)) if len(dd) else 0.0
    # deepest point including the worst open loss of each trade
    worst_open = 0.0
    if len(taken):
        pre = taken["equity"].to_numpy() - taken["pnl"].to_numpy()
        lows = pre + taken["worst_open_pnl"].to_numpy()
        run_peak = np.maximum.accumulate(np.r_[start, taken["equity"].to_numpy()])[:-1]
        worst_open = float(np.max(run_peak - lows)) if len(lows) else 0.0
    wins = taken["pnl"][taken["pnl"] > 0]
    losses = taken["pnl"][taken["pnl"] < 0]
    years = ((eq.index[-1] - eq.index[0]).days / 365.25) if len(eq) > 1 else 0.0
    cagr = ((final / start) ** (1 / years) - 1) * 100 if years > 0.25 and final > 0 else np.nan
    streak = longest = 0
    for p in taken["pnl"]:
        streak = streak + 1 if p < 0 else 0
        longest = max(longest, streak)
    status = ledger["status"].value_counts().to_dict() if len(ledger) else {}
    return {
        "start_balance": start,
        "final_equity": final,
        "net_pnl": final - start,
        "return_pct": (final / start - 1) * 100,
        "cagr_pct": cagr,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_incl_open": max(max_dd, worst_open),
        "trades_taken": int(len(taken)),
        "trades_signalled": int(len(ledger)),
        "win_rate": float((taken["pnl"] > 0).mean()) if len(taken) else np.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "longest_losing_streak": longest,
        "max_leverage_needed": float(ledger["leverage_needed"].replace(np.inf, np.nan).max())
        if len(ledger) else np.nan,
        "broker_leverage": market.leverage,
        "status_counts": status,
        "stopped_out": any("stopped out" in s for s in status),
    }
