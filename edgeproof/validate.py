"""Is it an edge? The gate battery.

A backtest that shows profit answers "did this make money on this history?".
That is a much weaker question than "does this rule carry information about
future prices?", and most of the ways to confuse the two are mechanical. Each
gate below targets one of them:

  control      Same trades, random direction. If the direction call cannot beat
               a coin flip on its own entries, the "edge" came from the bracket,
               the costs or luck.
  drift-free   The market's trend is removed - each calendar year's average
               return is taken out - and the strategy is re-run FROM SCRATCH on
               that path. A rule that profited only because the market went up
               (or down) fails here. This is the gate that catches beta; the
               others are easily fooled by a long-biased rule in a rising market.
  bootstrap    Whole days of trades are resampled. The 5th percentile of the
               average must stay above zero.
  winners      The top 5% of trades are removed. A result carried by a handful
               of outliers will not repeat.
  halves       Profitable in both the first and the second half of the history.
  holdout      The most recent part of the data, which you should treat as
               unseen. Positive raw AND drift-free.
  symbols      With several markets loaded: positive on at least two thirds.

And probes that do not fail a strategy but flag it as FRAGILE:

  delay        Entered one and two bars late. A real effect fades gently; an
               artefact or an effect too fast to trade collapses.
  costs x2     Still positive at double the spread, commission and slippage?
  limit fill   For limit orders: still positive if price must trade THROUGH the
               limit, not merely touch it?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd

from . import engine
from .data import PriceData, add_atr, resample, tf_minutes
from .engine import EngineConfig
from .market import MarketSpec
from .strategy import Strategy


@dataclass
class ValidationConfig:
    holdout_frac: float = 0.25
    control_draws: int = 30
    bootstrap_reps: int = 1000
    bootstrap_block: str = "D"
    winner_drop: float = 0.05
    min_trades: int = 30
    delays: tuple[int, ...] = (1, 2)
    cost_mult: float = 2.0
    run_drift_free: bool = True
    run_probes: bool = True
    #: Parameter check: each numeric setting moved this fraction down and up
    #: (0 = off). Informational - it adds a note, never changes the verdict.
    param_nudge: float = 0.2
    seed: int = 7


@dataclass
class Gate:
    key: str
    name: str
    passed: bool | None          # None = not applicable / not enough data
    value: str
    rule: str
    why: str


@dataclass
class Validation:
    trades: pd.DataFrame
    gates: list[Gate]
    probes: dict
    verdict: str
    reasons: list[str]
    control_means: np.ndarray
    detrended: pd.DataFrame
    per_symbol: pd.DataFrame
    yearly: pd.DataFrame
    holdout_start: pd.Timestamp | None
    notes: list[str] = field(default_factory=list)

    @property
    def mean_r(self) -> float:
        return float(self.trades["r"].mean()) if len(self.trades) else float("nan")


# ---------------------------------------------------------------- helpers
def detrend_yearly(bars: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Remove each calendar year's mean log return. Returns (bars, scale).

    One constant per year: volatility, gaps, fat tails and intraday shape are
    untouched, only the drift goes. ``scale`` is the per-bar price multiplier,
    used to keep trading costs the same fraction of price.
    """
    c = bars["close"].to_numpy(float)
    r = np.zeros(len(c))
    r[1:] = np.log(c[1:] / c[:-1])
    r[~np.isfinite(r)] = 0.0
    years = bars.index.year.to_numpy()
    drift = np.zeros(len(c))
    for y in np.unique(years):
        sel = years == y
        drift[sel] = r[sel].mean()
    scale = np.exp(-np.cumsum(drift))
    out = bars.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].to_numpy(float) * scale
    return out, scale


def block_bootstrap(times: pd.Series, r: np.ndarray, reps: int, block: str,
                    rng: np.random.Generator) -> np.ndarray:
    """Means of ``reps`` resamples of whole blocks (calendar days by default)."""
    if len(r) == 0:
        return np.array([])
    keys = pd.DatetimeIndex(times).tz_convert("UTC").floor(block)
    ids, _ = pd.factorize(keys)
    sums = np.bincount(ids, weights=r)
    counts = np.bincount(ids).astype(float)
    nb = len(sums)
    picks = rng.integers(0, nb, size=(reps, nb))
    return sums[picks].sum(axis=1) / counts[picks].sum(axis=1)


def cap_top(r: np.ndarray, frac: float) -> float:
    """Mean R with the best ``frac`` of trades capped at the (1-frac) quantile.

    Capping, not deleting. Deleting the top 5% sinks any small edge traded with a
    fixed target - those trades are ordinary full-size winners, not outliers -
    so it measures effect size rather than outlier dependence. Capping leaves a
    strategy with a consistent payoff untouched and still breaks one whose
    profit lives in a handful of outsized wins, which is the thing to catch.
    """
    if len(r) < 10:
        return float("nan")
    cap = np.quantile(r, 1 - frac)
    return float(np.minimum(r, cap).mean())


def lookahead_check(strategy: Strategy, bars: pd.DataFrame,
                    cuts: tuple[float, ...] = (0.5, 0.7, 0.9)) -> tuple[bool, str]:
    """Does the strategy read bars it could not have seen yet?

    A decision at bar i may use bars 0..i only. So running the strategy on the
    data cut off after bar k must give exactly the same signals, up to k, as
    running it on everything. Any difference means the code looked ahead -
    the most common bug in a hand-written strategy, and one that makes any
    backtest look better than reality.
    """
    full = strategy.generate(bars)
    cols = [c for c in ("bar", "direction", "stop", "stop_price", "target",
                        "target_price", "price") if c in full]
    n = len(bars)

    def ordered(df: pd.DataFrame) -> pd.DataFrame:
        # Same-bar signals in the same generation order must match; sort only by
        # bar, stably, so a reordering of the strategy's own output still shows.
        return df[cols].sort_values("bar", kind="stable").reset_index(drop=True)

    for frac in cuts:
        k = int(n * frac)
        if k < 50:
            continue
        part = strategy.generate(bars.iloc[:k])
        a = ordered(full[full["bar"] <= k - 1])
        b = ordered(part) if len(part) else part.reindex(columns=cols)
        if len(a) != len(b):
            return False, (f"with the data cut after bar {k:,}, the strategy produced "
                           f"{len(b):,} signals up to that point; with all the data it "
                           f"produced {len(a):,}")
        for c in cols:
            x = pd.to_numeric(a[c], errors="coerce").to_numpy(float)
            y = pd.to_numeric(b[c], errors="coerce").to_numpy(float)
            same = np.isclose(x, y, rtol=1e-9, atol=1e-12) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                i = int(np.flatnonzero(~same)[0])
                return False, (f"signal at bar {int(a['bar'].iloc[i]):,} changes its '{c}' "
                               f"when later bars are removed")
    return True, "signals are identical with future bars removed"


def _stack(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Several markets' trades as one table. Empty tables are left out: mixed in,
    they would turn the time columns into plain objects."""
    full = [f for f in frames if len(f)]
    if full:
        return pd.concat(full, ignore_index=True)
    out = engine.empty_trades()
    out.insert(0, "symbol", pd.Series(dtype=object))
    return out


def bar_spread(data: PriceData, market: MarketSpec, mult: float = 1.0) -> np.ndarray | None:
    """The spread of every base bar, when ``market`` is set to use the file's.

    The larger of the file's spread and the spread entered, so the entered value
    is a floor: a file that under-records the spread can never make trading
    cheaper than you said it is. None means the constant spread."""
    if not market.use_file_spread or "spread" not in data.bars:
        return None
    return np.fmax(data.bars["spread"].to_numpy(float), market.spread) * mult


@dataclass
class _Prepared:
    data: PriceData
    market: MarketSpec
    sig: pd.DataFrame
    signals: pd.DataFrame
    trades: pd.DataFrame
    spread: np.ndarray | None = None


def prepare(data: PriceData, strategy: Strategy, timeframe: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strategy-timeframe bars (with ATR) and the strategy's signals on them."""
    base_min = data.timeframe_minutes
    want = tf_minutes(timeframe)
    if np.isfinite(base_min) and want < base_min * 0.9:
        raise ValueError(f"{data.symbol}: the data is {data.report.timeframe}; it cannot be "
                         f"traded on the finer {timeframe} timeframe.")
    sig = add_atr(resample(data.bars, timeframe))
    signals = strategy.generate(sig)
    return sig, signals


def run_backtest(data: PriceData, strategy: Strategy, timeframe: str, market: MarketSpec,
                 cfg: EngineConfig | None = None) -> pd.DataFrame:
    """Plain backtest, no validation. One row per trade."""
    sig, signals = prepare(data, strategy, timeframe)
    tr = engine.run(sig, data.bars, signals, market, cfg, spread=bar_spread(data, market))
    tr.insert(0, "symbol", data.symbol)
    return tr


#: Parameters that are not settings of the rule and are never nudged.
_NOT_TUNED = {"seed", "random_seed"}


def tunable_params(strategy: Strategy) -> list:
    """The numeric settings a parameter check nudges: no switches, no lists of
    choices, no random seeds."""
    return [p for p in strategy.params
            if p.choices is None and not isinstance(p.default, bool)
            and isinstance(p.default, (int, float)) and p.name.lower() not in _NOT_TUNED]


def nudged_values(p, value, frac: float) -> list:
    """``value`` moved down and up by ``frac`` (at least one step for whole
    numbers), kept inside the parameter's range."""
    out = []
    if isinstance(p.default, float) and value == 0:
        return out                                    # 0 usually means "off"
    for sign in (-1, 1):
        if isinstance(p.default, int):
            w = value + sign * max(1, int(round(abs(value) * frac)))
        else:
            w = value * (1 + sign * frac)
        if p.min is not None:
            w = max(w, p.min)
        if p.max is not None:
            w = min(w, p.max)
        w = int(round(w)) if isinstance(p.default, int) else float(w)
        if w != value and w not in out:
            out.append(w)
    return out


def parameter_check(prepared: list[_Prepared], strategy: Strategy, cfg: EngineConfig,
                    frac: float, tick: Callable[[str], None] = lambda m: None) -> list[dict]:
    """The same backtest with each numeric setting nudged by ``frac`` either way.

    A real effect is a broad hill: lookback 16 and 24 do about as well as 20. A
    rule tuned on this history is a spike - move one setting a little and the
    profit is gone. Plain backtests, no gates: this is about the shape around
    the chosen settings, not about any one run."""
    rows = []
    for p in tunable_params(strategy):
        v = strategy.values[p.name]
        for w in nudged_values(p, v, frac):
            try:
                s = type(strategy)(**{**strategy.values, p.name: w})
                parts = [engine.run(q.sig, q.data.bars, s.generate(q.sig), q.market, cfg,
                                    spread=q.spread)["r"].to_numpy(float) for q in prepared]
            except Exception:  # noqa: BLE001 - a setting the rule cannot run with is skipped
                continue
            r = np.concatenate(parts) if parts else np.array([])
            rows.append(dict(param=p.name, base=v, value=w, trades=int(len(r)),
                             mean_r=float(r.mean()) if len(r) else float("nan")))
        tick(f"parameter check: {p.name}")
    return rows


# ---------------------------------------------------------------- main entry
def evaluate(datasets: list[PriceData], strategy: Strategy, timeframe: str,
             markets: dict[str, MarketSpec] | MarketSpec, cfg: EngineConfig | None = None,
             vcfg: ValidationConfig | None = None,
             progress: Callable[[float, str], None] | None = None) -> Validation:
    """Backtest ``strategy`` on every dataset and run the full gate battery."""
    cfg = cfg or EngineConfig()
    vcfg = vcfg or ValidationConfig()
    rng = np.random.default_rng(vcfg.seed)
    say = progress or (lambda f, m: None)
    if isinstance(markets, MarketSpec):
        markets = {d.symbol: markets for d in datasets}

    check_params = vcfg.run_probes and vcfg.param_nudge > 0
    steps = len(datasets) * (2 + (1 if vcfg.run_drift_free else 0)
                             + (len(vcfg.delays) + 2 if vcfg.run_probes else 0)) + 2 \
        + (len(tunable_params(strategy)) if check_params else 0)
    done = 0

    def tick(msg: str) -> None:
        nonlocal done
        done += 1
        say(min(done / steps, 0.99), msg)

    prepared: list[_Prepared] = []
    for d in datasets:
        tick(f"{d.symbol}: generating signals")
        sig, signals = prepare(d, strategy, timeframe)
        m = markets[d.symbol]
        spread = bar_spread(d, m)
        tr = engine.run(sig, d.bars, signals, m, cfg, spread=spread)
        tr.insert(0, "symbol", d.symbol)
        prepared.append(_Prepared(d, m, sig, signals, tr, spread))
        tick(f"{d.symbol}: {len(tr)} trades")

    look_ok, look_msg = (lookahead_check(strategy, prepared[0].sig) if prepared
                         else (True, "no data"))
    tick("lookahead check")

    trades = _stack([p.trades for p in prepared])
    trades = trades.sort_values("entry_time", kind="stable").reset_index(drop=True)
    r = trades["r"].to_numpy(float)
    n = len(r)
    notes: list[str] = []

    # ---- control: same fills, random direction
    # A replayed trade's result depends only on its own direction, so every trade
    # is resolved once long and once short, and each draw just picks one of the
    # two per trade. Identical numbers to replaying every draw from scratch, for
    # two replays in total instead of one per draw.
    both_ways: list[tuple[np.ndarray, np.ndarray] | None] = []
    for p in prepared:
        if len(p.trades):
            up = np.ones(len(p.trades), int)
            both_ways.append((engine.replay(p.data.bars, p.trades, up, p.market, cfg,
                                            spread=p.spread),
                              engine.replay(p.data.bars, p.trades, -up, p.market, cfg,
                                            spread=p.spread)))
        else:
            both_ways.append(None)
    control_means = np.array([])
    if n:
        draws = []
        for _ in range(vcfg.control_draws):
            parts = []
            for p, bw in zip(prepared, both_ways):
                if bw is not None:
                    dirs = rng.choice([-1, 1], size=len(p.trades))
                    parts.append(np.where(dirs > 0, bw[0], bw[1]))
            allr = np.concatenate(parts) if parts else np.array([])
            draws.append(np.nanmean(allr) if len(allr) else np.nan)
        control_means = np.array(draws, float)
    tick("random-direction control")

    # ---- drift-free twin, strategy re-run from scratch
    detr = pd.DataFrame(columns=trades.columns)
    drift_diag = {}
    if vcfg.run_drift_free and n:
        parts = []
        for p, bw in zip(prepared, both_ways):
            bars_d, scale = detrend_yearly(p.data.bars)
            sig_d = add_atr(resample(bars_d, timeframe))
            tr_d = engine.run(sig_d, bars_d, strategy.generate(sig_d), p.market, cfg, scale=scale,
                              spread=p.spread)
            tr_d.insert(0, "symbol", p.data.symbol)
            parts.append(tr_d)
            # Calibration: on the SAME fills, always-long minus always-short is
            # twice the drift's effect. It should shrink to about zero once the
            # path is detrended - if it does not, the detrend is not doing its job.
            if len(p.trades) >= 10:
                raw_gap = np.nanmean(bw[0]) - np.nanmean(bw[1])
                detr_gap = float("nan")
                if len(tr_d) >= 10:
                    upd = np.ones(len(tr_d), int)
                    detr_gap = np.nanmean(engine.replay(bars_d, tr_d, upd, p.market, cfg, scale,
                                                        p.spread)) \
                        - np.nanmean(engine.replay(bars_d, tr_d, -upd, p.market, cfg, scale,
                                                   p.spread))
                drift_diag[p.data.symbol] = (float(raw_gap), float(detr_gap))
            tick(f"{p.data.symbol}: drift-free re-run")
        detr = _stack(parts).sort_values("entry_time").reset_index(drop=True)

    # ---- probes
    probes: dict = {"delay": {}, "cost": None, "limit_fill": None,
                    "drift_long_minus_short": drift_diag, "params": []}
    if vcfg.run_probes and n:
        for k in vcfg.delays:
            rr = [engine.run(p.sig, p.data.bars, p.signals, p.market, replace(cfg, delay=k),
                             spread=p.spread)["r"] for p in prepared]
            vals = pd.concat(rr).to_numpy(float) if rr else np.array([])
            probes["delay"][k] = float(np.mean(vals)) if len(vals) else np.nan
            tick(f"entry delay +{k}")
        rr = [engine.run(p.sig, p.data.bars, p.signals, p.market.scaled(vcfg.cost_mult), cfg,
                         spread=bar_spread(p.data, p.market, vcfg.cost_mult))["r"]
              for p in prepared]
        vals = pd.concat(rr).to_numpy(float) if rr else np.array([])
        probes["cost"] = float(np.mean(vals)) if len(vals) else np.nan
        tick(f"costs x{vcfg.cost_mult:g}")
        if (trades["order"] == "limit").any():
            rr = [engine.run(p.sig, p.data.bars, p.signals, p.market,
                             replace(cfg, limit_fill="penetrate"), spread=p.spread)["r"]
                  for p in prepared]
            vals = pd.concat(rr).to_numpy(float) if rr else np.array([])
            probes["limit_fill"] = float(np.mean(vals)) if len(vals) else np.nan
        tick("limit-fill probe")
        if check_params:
            probes["params"] = parameter_check(prepared, strategy, cfg, vcfg.param_nudge, tick)
            probes["param_nudge"] = vcfg.param_nudge

    say(1.0, "scoring")
    probes["lookahead"] = (look_ok, look_msg)
    return _score(trades, detr, control_means, probes, prepared, vcfg, rng, notes)


def _score(trades, detr, control_means, probes, prepared, vcfg, rng, notes) -> Validation:
    r = trades["r"].to_numpy(float)
    n = len(r)
    mean = float(r.mean()) if n else float("nan")
    gates: list[Gate] = []

    def add(key, name, passed, value, rule, why):
        gates.append(Gate(key, name, passed, value, rule, why))

    look_ok, look_msg = probes.get("lookahead", (True, ""))
    add("lookahead", "No peeking at future bars", look_ok, look_msg,
        "same signals with later bars removed",
        "The strategy is re-run with the data cut short. A signal that changes when later "
        "bars are removed was using information it could not have had - the most common bug "
        "in a hand-written strategy, and one that makes any result look better than reality.")
    add("trades", "Enough trades", n >= vcfg.min_trades, f"{n:,}",
        f">= {vcfg.min_trades}",
        "With fewer trades the average R is mostly noise. 100+ is far better.")
    add("positive", "Profitable after costs", n > 0 and mean > 0, f"{mean:+.3f} R",
        "> 0 R per trade",
        "Average result per trade in multiples of the stop distance, after spread, "
        "commission, slippage and swap.")

    # A significance test, not "above the controls' average". A strategy whose
    # direction is itself random sits above that average half the time - and on a
    # market where trends persist, a random entry with a 2R target and 1R stop is
    # PROFITABLE in either direction, because directional paths tend to run
    # straight to one barrier and the target pays double. Judged on the average,
    # random entries passed every gate on the planted-trend demo. The profit there
    # comes from the bracket and the market, not from the strategy's decision.
    ctl = float(np.nanmean(control_means)) if len(control_means) else float("nan")
    ctl_sd = float(np.nanstd(control_means, ddof=1)) if len(control_means) > 2 else float("nan")
    z = (mean - ctl) / ctl_sd if np.isfinite(ctl_sd) and ctl_sd > 0 else float("nan")
    pval = 0.5 * math.erfc(z / math.sqrt(2)) if np.isfinite(z) else float("nan")
    add("control", "Beats a coin flip", (z > 1.645) if np.isfinite(z) else None,
        f"{mean:+.3f} vs {ctl:+.3f} R  (z = {z:.1f}, p = {pval:.3f})",
        "beats random direction with 95% confidence",
        "The same entries and the same stop/target distances, but the direction chosen by "
        "coin flip, many times. If a random direction does about as well, the strategy's "
        "long-or-short call carries no information: any profit is coming from the "
        "stop/target bracket and how the market moves, and any entry would have done.")

    dmean = float(detr["r"].mean()) if len(detr) else float("nan")
    # Held to the same standard as the raw result: the drift-free bootstrap's 5th
    # percentile must clear zero, not merely the mean. Judged on sign alone, a
    # long-only rule on a trending random walk - no edge at all once the trend is
    # gone - passed on 2 seeds in 10, because ~200 zero-edge trades land above
    # zero by chance about a third of the time.
    dboot = (block_bootstrap(detr["entry_time"], detr["r"].to_numpy(float),
                             vcfg.bootstrap_reps, vcfg.bootstrap_block, rng)
             if len(detr) >= 10 else np.array([]))
    dp05 = float(np.percentile(dboot, 5)) if len(dboot) else float("nan")
    add("drift", "Survives drift removal",
        (dmean > 0 and dp05 > 0) if len(detr) >= 10 else None,
        f"{dmean:+.3f} R (5th pct {dp05:+.3f}) on {len(detr):,} trades" if len(detr) else "not run",
        "> 0 R with the trend removed, with 95% confidence",
        "Each year's average trend is taken out of the prices and the strategy is re-run "
        "from scratch. A rule that only made money because the market rose (or fell) fails "
        "here - and this is the one gate that reliably catches that. The other gates are "
        "easily fooled by a long-only rule in a rising market.")

    boot = block_bootstrap(trades["entry_time"], r, vcfg.bootstrap_reps,
                           vcfg.bootstrap_block, rng) if n else np.array([])
    p05 = float(np.percentile(boot, 5)) if len(boot) else float("nan")
    add("bootstrap", "Not one lucky run", (p05 > 0) if len(boot) else None,
        f"5th percentile {p05:+.3f} R",
        "5th percentile of resampled averages > 0",
        f"Whole days of trades are resampled {vcfg.bootstrap_reps:,} times. Even the "
        "unlucky 5th percentile of those averages must stay above zero.")

    dw = cap_top(r, vcfg.winner_drop)
    add("winners", "Not carried by a few big wins", (dw > 0) if np.isfinite(dw) else None,
        f"{dw:+.3f} R with the top {vcfg.winner_drop:.0%} capped",
        f"> 0 R with the best {vcfg.winner_drop:.0%} of trades capped",
        f"The best {vcfg.winner_drop:.0%} of trades are cut down to the size of an ordinary "
        "good trade. If the profit disappears, it depended on a few outsized wins that "
        "will not repeat on schedule.")

    halves = None
    if n >= 20:
        mid = trades["entry_time"].iloc[n // 2]
        a = trades.loc[trades["entry_time"] < mid, "r"].mean()
        b = trades.loc[trades["entry_time"] >= mid, "r"].mean()
        halves = (a, b)
    add("halves", "Works in both halves", (halves[0] > 0 and halves[1] > 0) if halves else None,
        f"{halves[0]:+.3f} / {halves[1]:+.3f} R" if halves else "too few trades",
        "both > 0", "Profitable in the first half of the history and in the second half.")

    hstart = None
    if n:
        lo = min(p.data.bars.index[0] for p in prepared)
        hi = max(p.data.bars.index[-1] for p in prepared)
        hstart = hi - (hi - lo) * vcfg.holdout_frac
        h = trades[trades["entry_time"] >= hstart]["r"]
        hd = detr[detr["entry_time"] >= hstart]["r"] if len(detr) else pd.Series(dtype=float)
        ok = None
        if len(h) >= 10:
            ok = bool(h.mean() > 0 and (len(hd) < 10 or hd.mean() > 0))
        if len(hd) >= 10:
            dpart = f", {hd.mean():+.3f} R drift-free"
        elif len(detr):
            dpart = f", drift-free not judged ({len(hd)} trades)"
        else:
            dpart = ""
        val = f"{h.mean():+.3f} R raw{dpart} on {len(h)} trades"
        if len(h) < 10:
            val = f"only {len(h)} trades - not judged"
        add("holdout", "Holds up on the latest data", ok, val,
            f"last {vcfg.holdout_frac:.0%} of the history > 0",
            f"The most recent {vcfg.holdout_frac:.0%} of the data, from "
            f"{hstart:%Y-%m-%d}. Treat it as unseen: if you tuned the strategy while looking "
            "at it, this gate means nothing. Most strategies that pass everything else fail here.")

    per = (trades.groupby("symbol")["r"].agg(trades="size", mean_r="mean",
                                            win_rate=lambda x: (x > 0).mean())
           if n else pd.DataFrame(columns=["trades", "mean_r", "win_rate"]))
    # Every market that was loaded, in load order - a market where the rule never
    # traded counts as one where it did not work, not as one that was not tested.
    # (Several files of the same symbol are one market.)
    symbols = list(dict.fromkeys(p.data.symbol for p in prepared))
    per = per.reindex(symbols)
    per.index.name = "symbol"
    per["trades"] = pd.to_numeric(per["trades"]).fillna(0).astype(int)
    if len(detr):
        per["drift_free_r"] = detr.groupby("symbol")["r"].mean()
    if len(symbols) >= 2:
        pos = int((per["mean_r"] > 0).sum())
        need = math.ceil(len(per) * 2 / 3)
        add("symbols", "Works across markets", pos >= need, f"{pos} of {len(per)} positive",
            f">= {need} of {len(per)}",
            "The same rule, unchanged, should work on most markets you load. A rule that "
            "works on one market only is usually fitted to that market's history.")

    yearly = (trades.assign(year=trades["entry_time"].dt.year)
              .groupby("year")["r"].agg(trades="size", mean_r="mean") if n else pd.DataFrame())

    # ---- probes -> warnings
    reasons: list[str] = []
    warn: list[str] = []
    if n and probes.get("delay"):
        k1 = min(probes["delay"])
        v1 = probes["delay"][k1]
        if mean > 0 and np.isfinite(v1) and v1 < 0.5 * mean:
            warn.append(f"Entering {k1} bar late cuts the result from {mean:+.3f} to {v1:+.3f} R: "
                        "possible lookahead, or an effect too fast to trade.")
    if n and probes.get("cost") is not None and np.isfinite(probes["cost"]) and probes["cost"] <= 0:
        warn.append(f"Loses money at {vcfg.cost_mult:g}x costs ({probes['cost']:+.3f} R): "
                    "very sensitive to spread and execution.")
    lf = probes.get("limit_fill")
    if n and lf is not None and np.isfinite(lf) and (lf <= 0 or (mean > 0 and lf < 0.5 * mean)):
        warn.append(f"Needs to be filled the instant price touches the limit: requiring price to "
                    f"trade through it gives {lf:+.3f} R.")
    amb = float(trades["ambiguous"].mean()) if n else 0.0
    if amb > 0.10:
        notes.append(f"{amb:.0%} of trades had a bar containing both the stop and the target "
                     "(counted as losses). Finer data would give a more reliable answer.")
    probes["ambiguous_share"] = amb
    # Informational for now: a note, not a FRAGILE warning, until its false-alarm
    # rate on the demo markets has been measured like the gates'.
    pc = probes.get("params") or []
    weak = [x for x in pc if n and mean > 0 and np.isfinite(x["mean_r"])
            and x["mean_r"] < 0.5 * mean]
    if weak:
        worst = min(weak, key=lambda x: x["mean_r"])
        notes.append(
            f"Moving one setting by {vcfg.param_nudge:.0%} loses more than half the result in "
            f"{len(weak)} of {len(pc)} tries - worst: {worst['param']} {worst['base']:g} -> "
            f"{worst['value']:g} gives {worst['mean_r']:+.3f} R. A real effect rarely hangs on one "
            "exact setting; this one may be tuned to the history.")

    failed = [g for g in gates if g.passed is False]
    if n < vcfg.min_trades:
        verdict = "NOT ENOUGH TRADES"
        reasons = [f"Only {n} trades; at least {vcfg.min_trades} are needed to judge anything."]
    elif failed:
        verdict = "FAIL"
        reasons = [f"{g.name}: {g.value}" for g in failed]
    elif warn:
        verdict = "FRAGILE"
        reasons = warn
    else:
        verdict = "PASS"
        reasons = ["Next step: forward-test it on a demo account or very small size before "
                   "trusting it with real money. Markets change; an edge that was real can stop."]
    if verdict == "FAIL" and warn:
        reasons += warn
    return Validation(trades, gates, probes, verdict, reasons, control_means, detr, per,
                      yearly, hstart, notes)
