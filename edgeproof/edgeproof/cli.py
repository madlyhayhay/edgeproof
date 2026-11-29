"""Command line.

    edgeproof list
    edgeproof demo  --kind momentum --out data/demo.csv
    edgeproof run   --data data/XAUUSD_M1.csv --tz NY+7 --preset "XAUUSD (gold)" \\
                    --strategy donchian --param lookback=20 --tf H1 --out results/

``run`` prints the verdict and writes trades.csv, gates.csv, summary.json and
(with plotly installed) report.html into ``--out``.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .account import AccountConfig, simulate
from .data import TIMEFRAMES, load_prices
from .engine import EngineConfig
from .market import PRESETS, MarketSpec
from .strategies import available
from .synthetic import KINDS, make_demo
from .validate import ValidationConfig, evaluate


def _find_strategy(name: str, folders: list[str]):
    found, errors = available(folders)
    for e in errors:
        print(f"warning: {e}", file=sys.stderr)
    key = name.lower().replace(" ", "").replace("_", "")
    for display, cls in found.items():
        cands = (display.lower().replace(" ", ""), cls.__name__.lower())
        if any(key == c or key in c for c in cands):
            return cls
    raise SystemExit(f"no strategy matches {name!r}. Try: edgeproof list")


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param needs name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _market(args) -> MarketSpec:
    if args.preset:
        if args.preset not in PRESETS:
            raise SystemExit(f"unknown preset {args.preset!r}; choose from {list(PRESETS)}")
        spec = PRESETS[args.preset]
    else:
        spec = MarketSpec()
    over = {k: v for k, v in dict(
        spread=args.spread, commission_per_lot=args.commission, slippage=args.slippage,
        swap_long=args.swap_long, swap_short=args.swap_short, contract_size=args.contract,
        leverage=args.leverage, min_lot=args.min_lot, lot_step=args.lot_step,
        quote_to_account=args.quote_to_account, price_is=args.price_is).items() if v is not None}
    return replace(spec, **over)


def cmd_list(_args) -> None:
    found, errors = available(["my_strategies"])
    print("Strategies")
    for display, cls in found.items():
        params = ", ".join(f"{p.name}={p.default!r}" for p in cls.params)
        print(f"  {cls.__name__:<22} {display}\n  {'':<22} {params}")
    for e in errors:
        print(f"  ! {e}")
    print("\nBroker presets (typical values - check your broker)")
    for k, s in PRESETS.items():
        print(f"  {k:<24} spread {s.spread:g}, commission {s.commission_per_lot:g}/lot, "
              f"contract {s.contract_size:g}, leverage 1:{s.leverage:g}")
    print("\nTimeframes: " + ", ".join(TIMEFRAMES))


def cmd_demo(args) -> None:
    d = make_demo(args.kind, years=args.years, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        d.bars.to_parquet(out)
    else:
        d.bars.to_csv(out, float_format="%.5f")
    print(f"wrote {len(d.bars):,} M1 bars to {out} ({KINDS[args.kind]['label']})")


def cmd_run(args) -> None:
    datasets = [load_prices(p, source_tz=args.tz) for p in args.data]
    for d in datasets:
        print(d.report.summary())
    cls = _find_strategy(args.strategy, args.strategy_dir)
    strat = cls(**_parse_params(args.param))
    tf = args.tf or cls.timeframe
    market = _market(args)
    specs = {d.symbol: replace(market, symbol=d.symbol) for d in datasets}
    cfg = EngineConfig(max_hold=args.max_hold, limit_fill=args.limit_fill)
    vcfg = ValidationConfig(holdout_frac=args.holdout, control_draws=args.draws,
                            bootstrap_reps=args.bootstrap)
    print(f"\n{strat!r} on {tf}\n")
    res = evaluate(datasets, strat, tf, specs, cfg, vcfg,
                   progress=lambda f, m: print(f"\r  {f:4.0%} {m:<40}", end="", flush=True))
    print("\r" + " " * 60 + "\r", end="")

    print(f"VERDICT: {res.verdict}")
    for r in res.reasons:
        print(f"  - {r}")
    print()
    for g in res.gates:
        mark = "PASS" if g.passed else ("n/a " if g.passed is None else "FAIL")
        print(f"  [{mark}] {g.name:<32} {g.value}")
    for n in res.notes:
        print(f"  note: {n}")

    acfg = AccountConfig(balance=args.balance,
                         sizing="fixed_lots" if args.lots else "risk_pct",
                         risk_pct=args.risk, lots=args.lots or 0.1,
                         min_lot_policy=args.min_lot_policy)
    accounts = {s: simulate(res.trades[res.trades["symbol"] == s], specs[s], acfg) for s in specs}
    print()
    for s, acc in accounts.items():
        st = acc.stats
        print(f"  {s}: {st['trades_taken']} trades taken, net {st['net_pnl']:+,.2f} "
              f"({st['return_pct']:+.1f}%), max drawdown {st['max_drawdown_pct']:.1f}%, "
              f"leverage needed up to 1:{st['max_leverage_needed']:.0f} "
              f"(broker 1:{st['broker_leverage']:.0f})")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tr = res.trades.drop(columns=[c for c in ("fill_idx", "end_idx", "ref", "is_limit")
                                      if c in res.trades])
        tr.to_csv(out / "trades.csv", index=False)
        pd.DataFrame([g.__dict__ for g in res.gates]).to_csv(out / "gates.csv", index=False)
        summary = {
            "verdict": res.verdict, "reasons": res.reasons, "strategy": repr(strat),
            "timeframe": tf, "trades": len(res.trades),
            "mean_r": None if not len(res.trades) else float(res.mean_r),
            "gates": {g.key: g.passed for g in res.gates},
            "accounts": {s: {k: (v if not isinstance(v, (np.floating, float)) or np.isfinite(v)
                                 else None) for k, v in a.stats.items()}
                         for s, a in accounts.items()},
            "markets": {s: m.as_dict() for s, m in specs.items()},
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        try:
            _report(out / "report.html", res, accounts, repr(strat), tf)
            print(f"\nwrote trades.csv, gates.csv, summary.json and report.html to {out}")
        except ImportError:
            print(f"\nwrote trades.csv, gates.csv and summary.json to {out} "
                  "(install plotly for report.html)")


def _report(path: Path, res, accounts, strat: str, tf: str) -> None:
    from . import plots

    figs = [plots.control_hist(res.control_means, res.mean_r),
            plots.cumulative_r(res.trades, res.detrended, res.holdout_start),
            plots.r_hist(res.trades)]
    figs += [plots.equity(a.equity, f"{s} - account equity") for s, a in accounts.items()]
    parts = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
             for i, f in enumerate(figs)]
    color = plots.VERDICT_COLORS.get(res.verdict, plots.SLATE)
    gates = "".join(
        f"<tr><td class='{'y' if g.passed else ('na' if g.passed is None else 'n')}'>"
        f"{'PASS' if g.passed else ('N/A' if g.passed is None else 'FAIL')}</td>"
        f"<td><b>{html.escape(g.name)}</b><br><span class='why'>{html.escape(g.why)}</span></td>"
        f"<td class='num'>{html.escape(g.value)}</td></tr>" for g in res.gates)
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in res.reasons)
    path.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>edgeproof report</title>
<style>
:root {{ --ink:#1B2430; --muted:#5B6774; --line:#E3E7EB; --bg:#F7F8F9; }}
body {{ background:var(--bg); color:var(--ink); margin:0;
  font-family:'IBM Plex Sans','Segoe UI',system-ui,sans-serif; }}
main {{ max-width:1080px; margin:0 auto; padding:28px 16px 64px; }}
h1 {{ font-size:1.6rem; letter-spacing:-.02em; margin:0 0 4px; }}
.sub {{ color:var(--muted); margin:0 0 18px; }}
.verdict {{ border-left:6px solid {color}; background:#fff; border-radius:8px; padding:14px 18px; margin-bottom:20px; }}
.verdict .v {{ font-family:'IBM Plex Mono',ui-monospace,monospace; font-size:1.4rem; color:{color}; }}
table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:8px; overflow:hidden; }}
td {{ border-bottom:1px solid var(--line); padding:10px 12px; vertical-align:top; }}
td.y {{ color:#1E7A4C; }} td.n {{ color:#B3261E; }} td.na {{ color:var(--muted); }}
td:first-child {{ font-family:'IBM Plex Mono',ui-monospace,monospace; width:4.5em; }}
.num {{ font-family:'IBM Plex Mono',ui-monospace,monospace; font-variant-numeric:tabular-nums; white-space:nowrap; }}
.why {{ color:var(--muted); font-size:.88rem; }}
.fig {{ background:#fff; border-radius:8px; padding:8px; margin-top:16px; overflow-x:auto; }}
</style></head><body><main>
<h1>edgeproof report</h1>
<p class="sub">{html.escape(strat)} on {html.escape(tf)} &middot; {len(res.trades):,} trades</p>
<div class="verdict"><div class="v">{html.escape(res.verdict)}</div><ul>{reasons}</ul></div>
<table>{gates}</table>
{''.join(f'<div class="fig">{p}</div>' for p in parts)}
</main></body></html>""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="edgeproof", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list strategies and broker presets").set_defaults(fn=cmd_list)

    d = sub.add_parser("demo", help="write a synthetic demo market to a file")
    d.add_argument("--kind", choices=list(KINDS), default="momentum")
    d.add_argument("--years", type=float, default=3.0)
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", default="data/demo.csv")
    d.set_defaults(fn=cmd_demo)

    r = sub.add_parser("run", help="backtest and validate a strategy")
    r.add_argument("--data", action="append", required=True,
                   help="price file; repeat for several markets")
    r.add_argument("--tz", default="UTC",
                   help="timezone of the file's timestamps: UTC, NY+7 (most MT4/MT5 brokers), "
                        "UTC+2, or an IANA name such as Europe/London")
    r.add_argument("--strategy", required=True)
    r.add_argument("--param", action="append", help="strategy parameter, name=value")
    r.add_argument("--tf", choices=list(TIMEFRAMES), help="strategy timeframe")
    r.add_argument("--strategy-dir", action="append", default=["my_strategies"])
    m = r.add_argument_group("broker and symbol")
    m.add_argument("--preset", help=f"one of: {', '.join(PRESETS)}")
    m.add_argument("--spread", type=float)
    m.add_argument("--commission", type=float, help="round turn, per lot, account currency")
    m.add_argument("--slippage", type=float)
    m.add_argument("--swap-long", type=float)
    m.add_argument("--swap-short", type=float)
    m.add_argument("--contract", type=float, help="contract size per lot")
    m.add_argument("--leverage", type=float, help="1:N")
    m.add_argument("--min-lot", type=float)
    m.add_argument("--lot-step", type=float)
    m.add_argument("--quote-to-account", type=float)
    m.add_argument("--price-is", choices=("bid", "mid"))
    a = r.add_argument_group("account")
    a.add_argument("--balance", type=float, default=10_000)
    a.add_argument("--risk", type=float, default=1.0, help="risk per trade, %% of equity")
    a.add_argument("--lots", type=float, help="fixed lots instead of risk sizing")
    a.add_argument("--min-lot-policy", choices=("skip", "round_up"), default="skip")
    v = r.add_argument_group("execution and validation")
    v.add_argument("--max-hold", type=int, default=48)
    v.add_argument("--limit-fill", choices=("touch", "penetrate"), default="touch")
    v.add_argument("--holdout", type=float, default=0.25)
    v.add_argument("--draws", type=int, default=30)
    v.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument("--out", help="folder for trades.csv, gates.csv, summary.json, report.html")
    r.set_defaults(fn=cmd_run)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
