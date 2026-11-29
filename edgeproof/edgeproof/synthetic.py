"""Synthetic markets with known answers - for demos and for testing the gates.

    random_walk   No predictability anywhere. Every strategy should FAIL.
    trending      A random walk with a strong upward drift and nothing else.
                  Long-biased rules look profitable; the drift-free gate should
                  catch them. This is the trap that fools most backtests.
    momentum      A real, planted effect: a hidden trend that drifts slowly and
                  persists for hours (half-life about 11 hours). Trend-following
                  rules have a genuine, tradeable edge here, which the gates
                  should find. The trend has no yearly direction, so removing
                  each year's drift leaves it intact - unlike the trending market.

The prices are invented. They are shaped like a 24/5 market - intraday
volatility peaks in the European and US sessions, weekends are closed, Monday
can gap - but they are not, and do not imitate, any real instrument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LoadReport, PriceData

KINDS = {
    "random_walk": dict(drift=0.0, trend=0.0,
                        label="Random walk - no edge exists; everything should fail"),
    "trending": dict(drift=0.60, trend=0.0,
                     label="Trending random walk - long-only rules look good; drift-free gate should catch them"),
    # A first version planted one-bar momentum (each 15-minute return carrying a
    # quarter of the previous one). The gates found it, and then the entry-delay
    # probe correctly flagged it FRAGILE: an effect that decays within one bar is
    # gone if you are one bar late. A demonstration of a tradeable edge needs a
    # persistent one, so the plant is a slow hidden trend instead.
    "momentum": dict(drift=0.0, trend=0.12,
                     label="Planted trends - trend-following has a real edge; it should pass"),
}
#: Persistence of the hidden trend per 15-minute step (half-life ~46 steps, ~11 h).
TREND_RHO = 0.985


def make_demo(kind: str = "momentum", years: float = 3.0, start: str = "2022-01-03",
              price: float = 100.0, annual_vol: float = 0.15, seed: int = 7,
              symbol: str | None = None) -> PriceData:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}")
    spec = KINDS[kind]
    rng = np.random.default_rng(seed)

    full = pd.date_range(pd.Timestamp(start, tz="UTC"),
                         periods=int(years * 365.25 * 1440), freq="1min")
    dow = full.day_of_week
    hrs = full.hour
    keep = (dow < 4) | ((dow == 4) & (hrs < 22))          # Mon 00:00 - Fri 22:00 UTC
    idx = full[keep].as_unit("ns")
    n = len(idx)

    hour = idx.hour.to_numpy()
    season = 0.55 + 0.9 * np.exp(-((hour - 13.5) / 4.0) ** 2)
    season /= season.mean()
    per_min = annual_vol / np.sqrt(252 * 1320)
    eps = rng.standard_normal(n) * per_min * season

    # planted hidden trend: an AR(1) drift per 15-minute step whose stationary
    # size is ``trend`` x the 15-minute volatility
    strength = spec["trend"]
    if strength:
        bucket = ((idx.asi8 - idx.asi8[0]) // (15 * 60_000_000_000)).astype(np.int64)
        ids, inv = np.unique(bucket, return_inverse=True)
        counts = np.bincount(inv).astype(float)
        sigma15 = per_min * np.sqrt(15)
        nu = rng.standard_normal(len(ids)) * strength * sigma15 * np.sqrt(1 - TREND_RHO ** 2)
        mu = np.zeros(len(ids))
        for t in range(1, len(ids)):
            mu[t] = TREND_RHO * mu[t - 1] + nu[t]
        eps = eps + (mu / counts)[inv]

    drift = np.log1p(spec["drift"]) / (252 * 1320)
    ret = eps + drift
    # Monday gaps
    new_week = np.r_[False, np.diff(idx.day_of_week.to_numpy()) < 0]
    ret[new_week] += rng.standard_normal(new_week.sum()) * per_min * 25

    logp = np.log(price) + np.cumsum(ret)
    close = np.exp(logp)
    open_ = np.r_[price, close[:-1]]
    open_[new_week] = close[new_week] * np.exp(-rng.standard_normal(new_week.sum()) * per_min * 2)
    wick = np.abs(rng.standard_normal((2, n))) * per_min * season * close * 0.6
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    bars = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                        index=pd.DatetimeIndex(idx, name="time"))

    name = symbol or f"DEMO_{kind.upper()}"
    rep = LoadReport(source=f"{name} (synthetic)", detected_format="generated",
                     rows_read=n, rows_kept=n, timezone="UTC", start=idx[0], end=idx[-1],
                     timeframe="M1", timeframe_minutes=1.0)
    return PriceData(symbol=name, bars=bars, report=rep)
