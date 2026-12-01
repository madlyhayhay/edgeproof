"""Turn signals into trades, conservatively, on the finest bars you have.

THE FILL RULES - each one exists because ignoring it has produced a fake edge.

1. A decision made at a bar's close fills no earlier than the NEXT bar's open.
   Filling at the signal bar's own close is lookahead; on a trend rule it was
   once worth +0.85R per trade of pure fiction.
2. Longs buy the ask and sell the bid; shorts the reverse. The data is treated
   as bid (MT4/MT5 exports) or mid, and the spread you enter is applied on
   every fill and every stop/target trigger. A short's stop is hit when the ASK
   reaches it, not the bid. With a per-bar spread (an MT5 export's spread
   column), each fill and each trigger uses the spread of its own bar - so a
   short stopped out at the rollover pays the rollover's spread.
3. Stops, targets and limit orders are resolved on the finest bars loaded, bar
   by bar. If a single bar contains both the stop and the target, the STOP is
   assumed to have come first. The count of such bars is reported, because it
   says how much your data's resolution is limiting the answer.
4. A gap through the stop fills at the bar's open, i.e. worse than the stop.
5. A limit order fills only when price actually trades to it, on the right side
   of the spread. "Touch" fills at the first contact; "penetrate" needs price to
   trade through by a margin, which is what a resting order really needs.
   On the bar a limit fills, only the stop is checked - whether the target was
   touched before or after the fill inside that bar is unknowable.
6. One position at a time. A signal that arrives while a trade is open is
   skipped, not queued.
7. Holding periods are counted in bars of the strategy timeframe, so a weekend
   does not eat a trade's allotted time.

R multiples are net of spread, slippage, commission and swap, measured
against the stop distance from the actual fill.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import MarketSpec

_CHUNK = 4096


@dataclass
class EngineConfig:
    #: Default holding limit, in strategy-timeframe bars, when a signal gives none.
    max_hold: int = 48
    #: "touch" or "penetrate".
    limit_fill: str = "touch"
    #: How far through a limit price must trade in "penetrate" mode, in ATRs.
    penetrate_atr: float = 0.10
    #: Extra strategy bars before an order becomes live. Used by the lookahead probe.
    delay: int = 0
    #: Default life of a limit order in strategy bars.
    limit_valid: int = 12
    #: Overnight rollover time (UTC hour). Wednesday's rollover is charged three times.
    rollover_hour_utc: int = 22


TRADE_COLUMNS = [
    "symbol", "signal_time", "entry_time", "exit_time", "direction", "order",
    "entry", "exit", "stop_dist", "target_dist", "r", "exit_reason", "nights",
    "ambiguous", "mfe_r", "mae_r", "cost_r",
    # internal - used to replay the same fills in a different direction
    "fill_idx", "end_idx", "ref", "is_limit",
]
_UTC = "datetime64[ns, UTC]"
_DTYPES = {"signal_time": _UTC, "entry_time": _UTC, "exit_time": _UTC, "direction": "int64",
           "order": "object", "exit_reason": "object", "nights": "int64", "ambiguous": "bool",
           "fill_idx": "int64", "end_idx": "int64", "is_limit": "bool"}


def empty_trades() -> pd.DataFrame:
    """A trade table with no rows but the right column types, so that time
    columns stay times when it is combined with other markets' trades."""
    return pd.DataFrame({c: pd.Series(dtype=_DTYPES.get(c, "float64"))
                         for c in TRADE_COLUMNS if c != "symbol"})


@dataclass
class _Ctx:
    t: np.ndarray            # base bar open times, int64 ns
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    base_step: int           # ns
    market: MarketSpec
    cfg: EngineConfig
    scale: np.ndarray | None
    #: Bid and ask offsets to add to a data price: floats for a constant spread,
    #: one value per base bar when the spread varies bar by bar.
    bo: float | np.ndarray = 0.0
    ao: float | np.ndarray = 0.0


def _ctx(base: pd.DataFrame, market: MarketSpec, cfg: EngineConfig,
         scale: np.ndarray | None, spread: np.ndarray | None) -> _Ctx:
    t, o, h, l, c, step = _arrays(base)
    if spread is None:
        bo, ao = market.offsets()
    else:
        s = np.asarray(spread, float)
        if len(s) != len(t):
            raise ValueError(f"spread has {len(s):,} values for {len(t):,} bars")
        bo, ao = (-s / 2, s / 2) if market.price_is == "mid" else (0.0, s)
    return _Ctx(t, o, h, l, c, step, market, cfg, scale, bo, ao)


def _at(x: float | np.ndarray, i: int) -> float:
    """An offset on bar ``i``."""
    return float(x[i]) if isinstance(x, np.ndarray) else x


def _seg(x: float | np.ndarray, j: int, k: int) -> float | np.ndarray:
    """Offsets on bars ``j`` to ``k - 1`` (a float broadcasts over them)."""
    return x[j:k] if isinstance(x, np.ndarray) else x


def _arrays(base: pd.DataFrame) -> tuple:
    t = pd.DatetimeIndex(base.index).as_unit("ns").asi8
    o, h, l, c = (base[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    step = int(np.median(np.diff(t))) if len(t) > 1 else 60_000_000_000
    return t, o, h, l, c, step


_DAY = 86_400 * 10**9


def _nights(entry_ns: int, exit_ns: int, hour: int) -> int:
    """Rollovers crossed, Wednesday counted three times, weekends none."""
    if exit_ns <= entry_ns:
        return 0
    off = hour * 3_600 * 10**9
    first = (entry_ns - off) // _DAY + 1        # first day whose rollover is after entry
    last = (exit_ns - off) // _DAY              # last day whose rollover is at or before exit
    if last < first:
        return 0
    wd = (np.arange(first, last + 1) + 3) % 7   # 1970-01-01 was a Thursday; Monday = 0
    return int((wd < 5).sum() + 2 * (wd == 2).sum())


def _resolve(ctx: _Ctx, fill_idx: int, end_idx: int, d: int, ref: float, is_limit: bool,
             sd: float, td: float) -> dict | None:
    """Enter at ``fill_idx`` in direction ``d`` and walk forward to the exit."""
    m = ctx.market
    sc = float(ctx.scale[fill_idx]) if ctx.scale is not None else 1.0
    bid_in, ask_in = _at(ctx.bo, fill_idx) * sc, _at(ctx.ao, fill_idx) * sc
    slip = m.slippage * sc
    comm = m.per_unit(m.commission_per_lot) * sc

    long = d > 0
    if is_limit:
        entry = ref + (ask_in if long else bid_in)
    else:
        entry = ref + (ask_in + slip if long else bid_in - slip)
    if not (np.isfinite(sd) and sd > 0):
        return None
    stop = entry - sd if long else entry + sd
    has_t = np.isfinite(td) and td > 0
    tgt = (entry + td if long else entry - td) if has_t else np.nan
    # a long's exits trade on the bid, a short's on the ask - bar by bar when the
    # spread varies, so a short is stopped by the ask of the bar it happens on
    off = ctx.bo if long else ctx.ao

    o, h, l, c = ctx.o, ctx.h, ctx.l, ctx.c
    j = fill_idx
    exit_px = np.nan
    reason = ""
    exit_idx = end_idx
    ambiguous = False
    while j <= end_idx:
        k = min(j + _CHUNK, end_idx + 1)
        off_jk = _seg(off, j, k) * sc
        hh = h[j:k] + off_jk
        ll = l[j:k] + off_jk
        if long:
            sh = ll <= stop
            th = hh >= tgt if has_t else np.zeros(k - j, bool)
        else:
            sh = hh >= stop
            th = ll <= tgt if has_t else np.zeros(k - j, bool)
        if is_limit and j == fill_idx:
            th[0] = False
        si = np.flatnonzero(sh)
        ti = np.flatnonzero(th)
        s0 = si[0] if len(si) else -1
        t0 = ti[0] if len(ti) else -1
        if s0 >= 0 and (t0 < 0 or s0 <= t0):
            exit_idx = j + s0
            ambiguous = t0 == s0
            # A bar that OPENS beyond the stop fills at that open (a gap), which
            # also covers a stop tighter than the spread: stopped at once.
            op = o[exit_idx] + _at(off, exit_idx) * sc
            exit_px = (min(stop, op) - slip) if long else (max(stop, op) + slip)
            reason = "stop"
            break
        if t0 >= 0:
            exit_idx = j + t0
            exit_px = tgt
            reason = "target"
            break
        j = k
    if not reason:
        exit_idx = end_idx
        exit_px = c[end_idx] + _at(off, end_idx) * sc + (-slip if long else slip)
        reason = "time" if end_idx < len(c) - 1 else "end"

    entry_ns = int(ctx.t[fill_idx])
    exit_ns = int(ctx.t[exit_idx]) + ctx.base_step
    nights = _nights(entry_ns, exit_ns, ctx.cfg.rollover_hour_utc)
    swap = m.per_unit(m.swap_long if long else m.swap_short) * sc * nights
    gross = (exit_px - entry) * d
    r = (gross - comm + swap) / sd
    off_trade = _seg(off, fill_idx, exit_idx + 1) * sc
    seg_h = h[fill_idx:exit_idx + 1] + off_trade
    seg_l = l[fill_idx:exit_idx + 1] + off_trade
    if long:
        mfe = (seg_h.max() - entry) / sd
        mae = (seg_l.min() - entry) / sd
    else:
        mfe = (entry - seg_l.min()) / sd
        mae = (entry - seg_h.max()) / sd
    slip_paid = (0.0 if is_limit else slip) + (0.0 if reason == "target" else slip)
    # spread paid: a long buys the entry bar's ask and sells the exit bar's bid
    if long:
        spread_paid = ask_in - _at(ctx.bo, exit_idx) * sc
    else:
        spread_paid = _at(ctx.ao, exit_idx) * sc - bid_in
    cost = (spread_paid + comm + slip_paid - swap) / sd
    return dict(entry=entry, exit=exit_px, exit_idx=exit_idx, exit_ns=exit_ns, r=r,
                exit_reason=reason, nights=nights, ambiguous=ambiguous,
                mfe_r=mfe, mae_r=mae, cost_r=cost)


def _normalise_signals(sig: pd.DataFrame, cfg: EngineConfig) -> pd.DataFrame:
    s = sig.copy()
    for col in ("stop", "stop_price", "target", "target_price", "price", "valid", "hold"):
        if col not in s:
            s[col] = np.nan
    if "order" not in s:
        s["order"] = "market"
    s["order"] = s["order"].fillna("market").astype(str).str.lower()
    s["valid"] = s["valid"].fillna(cfg.limit_valid)
    s["hold"] = s["hold"].fillna(cfg.max_hold)
    s = s[s["direction"].isin([1, -1, 1.0, -1.0])]
    return s.sort_values("bar", kind="stable").reset_index(drop=True)


def run(signal_bars: pd.DataFrame, base: pd.DataFrame, signals: pd.DataFrame,
        market: MarketSpec, cfg: EngineConfig | None = None,
        scale: np.ndarray | None = None, spread: np.ndarray | None = None) -> pd.DataFrame:
    """Simulate the strategy's signals. Returns one row per trade taken.

    ``signal_bars`` are the bars the strategy saw (strategy timeframe, with
    ``atr``); ``base`` are the finest bars available, used to resolve fills and
    exits. ``scale`` multiplies every cost per base bar - used on a detrended
    copy of the market so costs stay the same fraction of price. ``spread``, one
    value per base bar in price units, replaces the market's constant spread:
    every fill and every stop/target trigger then uses the spread of its own bar.
    """
    cfg = cfg or EngineConfig()
    ctx = _ctx(base, market, cfg, scale, spread)
    t, o, h, l = ctx.t, ctx.o, ctx.h, ctx.l
    n_base = len(t)
    if n_base < 2 or signals is None or not len(signals):
        # Same columns as a run that traded: a market where the strategy never
        # signals used to come back WITH a symbol column and crash the caller.
        return empty_trades()

    sig_t = pd.DatetimeIndex(signal_bars.index).as_unit("ns").asi8
    n_sig = len(sig_t)
    atr = signal_bars["atr"].to_numpy(float) if "atr" in signal_bars else np.full(n_sig, np.nan)
    s = _normalise_signals(signals, cfg)

    rows = []
    busy = -1
    for row in s.itertuples(index=False):
        i = int(row.bar)
        d = int(row.direction)
        a_sig = i + 1 + cfg.delay                    # first bar the order is live in
        if a_sig >= n_sig:
            continue
        a = int(np.searchsorted(t, sig_t[a_sig], side="left"))
        if a >= n_base or a <= busy:
            continue
        sc = float(scale[a]) if scale is not None else 1.0
        sl = market.slippage * sc
        is_limit = row.order == "limit"
        if is_limit:
            price = float(row.price)
            if not np.isfinite(price):
                continue
            v_sig = min(a_sig + int(row.valid), n_sig - 1)
            v_end = int(np.searchsorted(t, sig_t[v_sig], side="left"))
            if v_sig == n_sig - 1:
                v_end = n_base
            if v_end <= a:
                continue
            pen = cfg.penetrate_atr * atr[i] if (cfg.limit_fill == "penetrate"
                                                and np.isfinite(atr[i])) else 0.0
            if d > 0:     # buy limit: the ask must come down to the price
                hit = np.flatnonzero(l[a:v_end] + _seg(ctx.ao, a, v_end) * sc <= price - pen)
            else:         # sell limit: the bid must come up to the price
                hit = np.flatnonzero(h[a:v_end] + _seg(ctx.bo, a, v_end) * sc >= price + pen)
            if not len(hit):
                continue
            fill_idx = a + int(hit[0])
            # a bar that opens beyond the limit fills at the (better) open
            if d > 0:
                ao = _at(ctx.ao, fill_idx) * sc
                fill_px = min(price, o[fill_idx] + ao)
                ref = fill_px - ao
            else:
                bo = _at(ctx.bo, fill_idx) * sc
                fill_px = max(price, o[fill_idx] + bo)
                ref = fill_px - bo
        else:
            fill_idx = a
            ref = o[fill_idx]
            fill_px = ref + (_at(ctx.ao, a) * sc + sl if d > 0 else _at(ctx.bo, a) * sc - sl)

        # stop / target distances measured from the actual fill
        if np.isfinite(row.stop_price):
            sd = (fill_px - row.stop_price) * d
        else:
            sd = float(row.stop)
        if np.isfinite(row.target_price):
            td = (row.target_price - fill_px) * d
        else:
            td = float(row.target) if np.isfinite(row.target) else np.nan
        if not (np.isfinite(sd) and sd > 0):
            continue
        if np.isfinite(td) and td <= 0:
            continue

        f_sig = int(np.searchsorted(sig_t, t[fill_idx], side="right")) - 1
        e_sig = f_sig + int(row.hold)
        if e_sig >= n_sig:
            end_idx = n_base - 1
        else:
            end_idx = int(np.searchsorted(t, sig_t[e_sig], side="left")) - 1
        end_idx = max(fill_idx, min(end_idx, n_base - 1))

        res = _resolve(ctx, fill_idx, end_idx, d, ref, is_limit, sd, td)
        if res is None:
            continue
        rows.append({
            "signal_time": pd.Timestamp(sig_t[i], tz="UTC"),
            "entry_time": pd.Timestamp(t[fill_idx], tz="UTC"),
            "exit_time": pd.Timestamp(res["exit_ns"], tz="UTC"),
            "direction": d, "order": "limit" if is_limit else "market",
            "entry": res["entry"], "exit": res["exit"], "stop_dist": sd,
            "target_dist": td, "r": res["r"], "exit_reason": res["exit_reason"],
            "nights": res["nights"], "ambiguous": res["ambiguous"],
            "mfe_r": res["mfe_r"], "mae_r": res["mae_r"], "cost_r": res["cost_r"],
            "fill_idx": fill_idx, "end_idx": end_idx, "ref": ref, "is_limit": is_limit,
        })
        busy = res["exit_idx"]
    if not rows:
        return empty_trades()
    return pd.DataFrame(rows, columns=[c for c in TRADE_COLUMNS if c != "symbol"])


def replay(base: pd.DataFrame, trades: pd.DataFrame, directions: np.ndarray,
           market: MarketSpec, cfg: EngineConfig | None = None,
           scale: np.ndarray | None = None, spread: np.ndarray | None = None) -> np.ndarray:
    """Re-run the SAME fills with different directions. Returns R per trade.

    This is the matched control: identical entry bars, entry levels and bracket
    distances, only the direction changes. The bracket is mirrored around the
    entry, so a flipped trade is never skipped because its target landed on the
    wrong side - a control that drops trades is no longer a control.
    """
    cfg = cfg or EngineConfig()
    if trades is None or not len(trades):
        return np.array([])
    ctx = _ctx(base, market, cfg, scale, spread)
    out = np.full(len(trades), np.nan)
    for k, tr in enumerate(trades.itertuples(index=False)):
        res = _resolve(ctx, int(tr.fill_idx), int(tr.end_idx), int(directions[k]),
                       float(tr.ref), bool(tr.is_limit), float(tr.stop_dist),
                       float(tr.target_dist))
        if res is not None:
            out[k] = res["r"]
    return out
