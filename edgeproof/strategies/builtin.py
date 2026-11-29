"""Built-in strategies.

These are examples of the interface, not recommendations. Run them through the
validation suite and most will fail - which is the point of the suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategy import Param, Strategy, crosses, empty_signals, market_signals

_STOP = Param("stop_atr", 2.0, 0.25, 10.0, 0.25, help="Stop distance in ATRs.")
_TARGET = Param("target_r", 2.0, 0.0, 10.0, 0.25,
                help="Target as a multiple of the stop distance. 0 = no target, exit on time.")


class RandomEntry(Strategy):
    name = "Random entries (no-edge baseline)"
    description = ("Fires at random bars in a random direction. It has no edge by construction: "
                   "use it to see what 'no edge' looks like, and to confirm the gates reject it.")
    timeframe = "H1"
    params = (
        Param("probability", 0.05, 0.001, 0.5, 0.005, help="Chance of a signal on any bar."),
        _STOP, _TARGET,
        Param("seed", 1, 0, 1_000_000, 1, help="Random seed."),
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.p.seed)
        # one draw per bar, row by row, so the signal on bar i does not depend on
        # how many bars follow it - which is what the lookahead check verifies
        u = rng.random((len(bars), 2))
        d = np.where(u[:, 0] < self.p.probability, np.where(u[:, 1] < 0.5, -1, 1), 0)
        return market_signals(bars, d, self.p.stop_atr, self.p.target_r)


class MovingAverageCross(Strategy):
    name = "Moving-average crossover"
    description = "Long when the fast average crosses above the slow one, short on the cross below."
    timeframe = "H1"
    params = (
        Param("fast", 20, 2, 500, 1, help="Fast average length, in bars."),
        Param("slow", 50, 3, 1000, 1, help="Slow average length, in bars."),
        Param("kind", "EMA", choices=("EMA", "SMA")),
        Param("long_only", False, help="Ignore the short signals."),
        _STOP, _TARGET,
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        c = bars["close"]
        if self.p.kind == "EMA":
            fast = c.ewm(span=self.p.fast, adjust=False).mean()
            slow = c.ewm(span=self.p.slow, adjust=False).mean()
        else:
            fast = c.rolling(self.p.fast).mean()
            slow = c.rolling(self.p.slow).mean()
        d = crosses(fast.to_numpy(), slow.to_numpy())
        d[: self.p.slow] = 0
        if self.p.long_only:
            d = np.where(d > 0, 1, 0)
        return market_signals(bars, d, self.p.stop_atr, self.p.target_r)


class DonchianBreakout(Strategy):
    name = "Donchian channel breakout"
    description = ("Long on the first close above the highest high of the previous N bars, "
                   "short on the first close below the lowest low.")
    timeframe = "H4"
    params = (
        Param("lookback", 20, 2, 500, 1, help="Channel length, in bars."),
        Param("long_only", False, help="Ignore the short signals."),
        _STOP, _TARGET,
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        n = self.p.lookback
        hh = bars["high"].rolling(n).max().shift(1).to_numpy()
        ll = bars["low"].rolling(n).min().shift(1).to_numpy()
        c = bars["close"].to_numpy()
        cp = np.r_[np.nan, c[:-1]]
        hp = np.r_[np.nan, hh[:-1]]
        lp = np.r_[np.nan, ll[:-1]]
        up = (c > hh) & ~(cp > hp)
        dn = (c < ll) & ~(cp < lp)
        d = np.where(up, 1, np.where(dn, -1, 0))
        if self.p.long_only:
            d = np.where(d > 0, 1, 0)
        return market_signals(bars, d, self.p.stop_atr, self.p.target_r)


class ZScore(Strategy):
    name = "Z-score extension"
    description = ("Measures how far the close is from the average of the previous N closes, in "
                   "standard deviations. 'follow' trades with a large move, 'fade' against it.")
    timeframe = "H1"
    params = (
        Param("lookback", 20, 5, 500, 1, help="Bars in the reference window."),
        Param("threshold", 3.0, 0.5, 10.0, 0.1, help="Size of the move, in standard deviations."),
        Param("mode", "follow", choices=("follow", "fade")),
        _STOP, _TARGET,
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        c = bars["close"]
        ref = c.shift(1)                      # previous bars only - no lookahead
        mu = ref.rolling(self.p.lookback).mean()
        sd = ref.rolling(self.p.lookback).std(ddof=1)
        z = ((c - mu) / sd).to_numpy()
        zp = np.r_[np.nan, z[:-1]]
        thr = self.p.threshold
        up = (z >= thr) & ~(zp >= thr)        # first bar into the zone
        dn = (z <= -thr) & ~(zp <= -thr)
        d = np.where(up, 1, np.where(dn, -1, 0))
        if self.p.mode == "fade":
            d = -d
        return market_signals(bars, d, self.p.stop_atr, self.p.target_r)


class InsideBarBreakout(Strategy):
    name = "Inside-bar breakout"
    description = ("After a bar that sits entirely inside the bar before it, trade the first close "
                   "beyond that 'mother' bar's high or low.")
    timeframe = "H1"
    params = (
        Param("max_wait", 3, 1, 50, 1, help="Bars after the inside bar during which a break counts."),
        _STOP, _TARGET,
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        h = bars["high"].to_numpy()
        l = bars["low"].to_numpy()
        c = bars["close"].to_numpy()
        n = len(bars)
        inside = np.zeros(n, bool)
        inside[1:] = (h[1:] < h[:-1]) & (l[1:] > l[:-1])
        d = np.zeros(n, int)
        for i in np.flatnonzero(inside):
            mh, ml = h[i - 1], l[i - 1]
            for j in range(i + 1, min(i + 1 + self.p.max_wait, n)):
                if c[j] > mh:
                    d[j] = 1
                    break
                if c[j] < ml:
                    d[j] = -1
                    break
        return market_signals(bars, d, self.p.stop_atr, self.p.target_r)


def pivots(high: np.ndarray, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Fractal swing highs/lows: strictly beyond the k bars on each side.
    A pivot at bar i is only KNOWN at bar i + k."""
    from numpy.lib.stride_tricks import sliding_window_view

    n = len(high)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    w = 2 * k + 1
    if n < w:
        return ph, pl
    hw = sliding_window_view(high, w)
    lw = sliding_window_view(low, w)
    ch, cl = hw[:, k], lw[:, k]
    ph[k:n - k] = (ch > hw[:, :k].max(1)) & (ch > hw[:, k + 1:].max(1))
    pl[k:n - k] = (cl < lw[:, :k].min(1)) & (cl < lw[:, k + 1:].min(1))
    return ph, pl


class Quasimodo(Strategy):
    name = "Quasimodo (QM) - limit entry"
    description = ("Left shoulder -> pullback -> a higher head -> a break below the pullback. A "
                   "LIMIT order is then placed back at the left shoulder's level, stop beyond the "
                   "head. Bullish setups are the mirror image. Shows how limit orders are handled.")
    timeframe = "M15"
    params = (
        Param("pivot", 5, 2, 20, 1, help="Bars each side that make a swing high or low."),
        Param("stop_buffer_atr", 0.5, 0.0, 5.0, 0.1, help="Extra stop room beyond the head, in ATRs."),
        Param("target_r", 2.0, 0.5, 10.0, 0.25, help="Target as a multiple of the stop distance."),
        Param("valid", 24, 1, 500, 1, help="Bars the limit order stays live."),
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        k = self.p.pivot
        high = bars["high"].to_numpy(float)
        low = bars["low"].to_numpy(float)
        atr = bars["atr"].to_numpy(float)
        n = len(bars)
        ph, pl = pivots(high, low, k)
        ph_i, pl_i = np.flatnonzero(ph), np.flatnonzero(pl)

        def nxt(arr: np.ndarray, i: int) -> int | None:
            j = int(np.searchsorted(arr, i, side="right"))
            return int(arr[j]) if j < len(arr) else None

        rows = []
        for side, tops, bots, hi, lo in ((-1, ph_i, pl_i, high, low), (1, pl_i, ph_i, -low, -high)):
            # bullish = bearish logic on the price mirror (-low, -high)
            for i_ls in tops:
                i_p = nxt(bots, i_ls)
                if i_p is None:
                    continue
                i_hd = nxt(tops, i_p)
                if i_hd is None or hi[i_hd] <= hi[i_ls]:
                    continue
                i_ll = nxt(bots, i_hd)
                if i_ll is None or lo[i_ll] >= lo[i_p]:
                    continue
                arm = i_ll + k                       # the LL is only confirmed here
                if arm >= n or not np.isfinite(atr[arm]) or atr[arm] <= 0:
                    continue
                apex = hi[i_ls] if side < 0 else -hi[i_ls]
                head = hi[i_hd] if side < 0 else -hi[i_hd]
                stop_dist = abs(head - apex) + self.p.stop_buffer_atr * atr[arm]
                rows.append((arm, side, stop_dist, stop_dist * self.p.target_r, apex))
        if not rows:
            return empty_signals()
        out = pd.DataFrame(rows, columns=["bar", "direction", "stop", "target", "price"])
        out["order"] = "limit"
        out["valid"] = self.p.valid
        # Two left shoulders can share one head and so arm on the same bar. Keep
        # the first, in a STABLE order: the default sort is not stable, and the
        # lookahead check caught the winner changing with the amount of data.
        out = out.sort_values("bar", kind="stable").drop_duplicates("bar", keep="first")
        return out.reset_index(drop=True)


BUILTIN: list[type[Strategy]] = [
    RandomEntry, MovingAverageCross, DonchianBreakout, ZScore, InsideBarBreakout, Quasimodo,
]
