"""Command line.

    edgeproof list
    edgeproof demo  --kind momentum --out data/demo.csv
    edgeproof run   --data data/XAUUSD_M1.csv --tz NY+7 --strategy donchian \\
                    --param lookback=20 --tf H1 --out results/

``run`` prints the verdict and writes trades.csv, gates.csv, summary.json and
(with plotly installed) report.html into ``--out``. Each file gets the broker
preset matching its symbol unless ``--preset`` says otherwise. With ``--strict``
the exit code is 1 unless the verdict is PASS, for scripts and CI.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import report
from .account import AccountConfig, simulate
from .data import TIMEFRAMES, load_prices
from .engine import EngineConfig
from .market import PRESETS, MarketSpec, find_preset, guess_preset
from .strategies import available
from .synthetic import KINDS, make_demo
from .validate import ValidationConfig, evaluate


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]", "", s.lower())


def _find_strategy(name: str, folders: list[str]):
    """Exact class or display name first; otherwise a unique partial match."""
    found, errors = available(folders)
    for e in errors:
        print(f"warning: {e}", file=sys.stderr)
    key = _norm(name)
    exact = [cls for display, cls in found.items() if key in (_norm(display), _norm(cls.__name__))]
    if exact:
        return exact[0]
    partial = list(dict.fromkeys(cls for display, cls in found.items()
                                 if key and (key in _norm(display) or key in _norm(cls.__name__))))
    if len(partial) == 1:
        return partial[0]
    if partial:
        raise SystemExit(f"{name!r} matches several strategies: "
                         f"{', '.join(c.__name__ for c in partial)}. Give the class name.")
    raise SystemExit(f"no strategy matches {name!r}. Try: edgeproof list")


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param needs name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _market(args, symbol: str) -> tuple[MarketSpec, str]:
    """The broker settings for one symbol, and the preset they started from."""
    want = args.preset or "auto"
    if want.lower() == "auto":
        key = guess_preset(symbol)
    else:
        key = find_preset(want)
        if key is None:
            raise SystemExit(f"unknown preset {want!r}; choose from {list(PRESETS)} or 'auto'")
    over = {k: v for k, v in dict(
        spread=args.spread, commission_per_lot=args.commission, slippage=args.slippage,
        swap_long=args.swap_long, swap_short=args.swap_short, contract_size=args.contract,
        leverage=args.leverage, min_lot=args.min_lot, lot_step=args.lot_step, max_lot=args.max_lot,
        quote_to_account=args.quote_to_account, price_is=args.price_is).items() if v is not None}
    if args.file_spread:
        over["use_file_spread"] = True
    return replace(PRESETS[key], symbol=symbol, **over), key


def _num(v, spec: str) -> str:
    return format(v, spec) if v is not None and np.isfinite(v) else "-"


def cmd_list(args) -> None:
    found, errors = available(args.strategy_dir)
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
    # Settle the strategy before loading data: a typo in a parameter should not
    # have to wait for a multi-gigabyte M1 file to load.
    cls = _find_strategy(args.strategy, args.strategy_dir)
    try:
        strat = cls(**_parse_params(args.param))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    tf = args.tf or cls.timeframe
    datasets = [load_prices(p, source_tz=args.tz) for p in args.data]
    for d in datasets:
        print(d.report.summary())

    specs: dict[str, MarketSpec] = {}
    print()
    for d in datasets:
        if d.symbol in specs:          # several files of one symbol share its settings
            continue
        spec, key = _market(args, d.symbol)
        specs[d.symbol] = spec
        print(f"{d.symbol}: broker settings from preset {key!r}"
              f"{' plus your overrides' if _has_overrides(args) else ''}")
        if args.file_spread:
            if "spread" in d.bars:
                print(f"  spread bar by bar from the file ({d.report.spread_unit}), "
                      f"at least {spec.spread:g}")
            else:
                print(f"  --file-spread: {d.symbol}'s file has no spread column; using "
                      f"{spec.spread:g} throughout", file=sys.stderr)
        if spec.spread == 0 and spec.commission_per_lot == 0 and spec.slippage == 0:
            print(f"  warning: {d.symbol} has no spread, commission or slippage - a cost-free "
                  "backtest flatters every strategy. Set --spread/--commission/--slippage "
                  "or a --preset.", file=sys.stderr)

    cfg = EngineConfig(max_hold=args.max_hold, limit_fill=args.limit_fill,
                       limit_valid=args.limit_valid)
    vcfg = ValidationConfig(holdout_frac=args.holdout, control_draws=args.draws,
                            bootstrap_reps=args.bootstrap, run_probes=not args.no_probes,
                            param_nudge=args.param_nudge, seed=args.seed)
    print(f"\n{strat!r} on {tf}\n")
    live = sys.stderr.isatty()

    def progress(f: float, m: str) -> None:
        if live:
            print(f"\r  {f:4.0%} {m:<40}", end="", file=sys.stderr, flush=True)

    res = evaluate(datasets, strat, tf, specs, cfg, vcfg, progress=progress)
    if live:
        print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)

    print(f"VERDICT: {res.verdict}")
    for r in res.reasons:
        print(f"  - {r}")
    print()
    for g in res.gates:
        mark = "PASS" if g.passed else ("n/a " if g.passed is None else "FAIL")
        print(f"  [{mark}] {g.name:<32} {g.value}")
    pc = res.probes.get("params") or []
    if pc:
        print(f"\n  Parameter check - each setting moved {vcfg.param_nudge:.0%} either way "
              f"(as set: {res.mean_r:+.3f} R)")
        for name in dict.fromkeys(x["param"] for x in pc):
            cells = "   ".join(f"{x['value']:g}: {x['mean_r']:+.3f}" for x in pc if x["param"] == name)
            print(f"    {name:<18} {cells}")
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
              f"leverage needed up to 1:{_num(st['max_leverage_needed'], '.0f')} "
              f"(broker 1:{st['broker_leverage']:.0f})")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        report.trades_frame(res).to_csv(out / "trades.csv", index=False)
        report.gates_frame(res).to_csv(out / "gates.csv", index=False)
        (out / "summary.json").write_text(
            report.summary_json(res, repr(strat), tf, accounts, specs), encoding="utf-8")
        try:
            (out / "report.html").write_text(
                report.html_report(res, accounts, repr(strat), tf, specs), encoding="utf-8")
            print(f"\nwrote trades.csv, gates.csv, summary.json and report.html to {out}")
        except ImportError:
            print(f"\nwrote trades.csv, gates.csv and summary.json to {out} "
                  "(install plotly for report.html)")

    if args.strict and res.verdict != "PASS":
        raise SystemExit(1)


_OVERRIDES = ("spread", "commission", "slippage", "swap_long", "swap_short", "contract",
              "leverage", "min_lot", "lot_step", "max_lot", "quote_to_account", "price_is")


def _has_overrides(args) -> bool:
    return any(getattr(args, k) is not None for k in _OVERRIDES)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="edgeproof", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="list strategies and broker presets")
    ls.add_argument("--strategy-dir", action="append", default=["my_strategies"])
    ls.set_defaults(fn=cmd_list)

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
    m.add_argument("--preset",
                   help="'auto' (default: the preset matching each file's symbol), a preset "
                        f"name ({', '.join(PRESETS)}) or its symbol, e.g. XAUUSD")
    m.add_argument("--spread", type=float)
    m.add_argument("--commission", type=float, help="round turn, per lot, account currency")
    m.add_argument("--slippage", type=float)
    m.add_argument("--swap-long", type=float)
    m.add_argument("--swap-short", type=float)
    m.add_argument("--contract", type=float, help="contract size per lot")
    m.add_argument("--leverage", type=float, help="1:N")
    m.add_argument("--min-lot", type=float)
    m.add_argument("--lot-step", type=float)
    m.add_argument("--max-lot", type=float)
    m.add_argument("--quote-to-account", type=float)
    m.add_argument("--price-is", choices=("bid", "mid"))
    m.add_argument("--file-spread", action="store_true",
                   help="use the spread recorded for each bar (MT5 exports have it), with the "
                        "preset or --spread value as the minimum")
    a = r.add_argument_group("account")
    a.add_argument("--balance", type=float, default=10_000)
    a.add_argument("--risk", type=float, default=1.0, help="risk per trade, %% of equity")
    a.add_argument("--lots", type=float, help="fixed lots instead of risk sizing")
    a.add_argument("--min-lot-policy", choices=("skip", "round_up"), default="skip")
    v = r.add_argument_group("execution and validation")
    v.add_argument("--max-hold", type=int, default=48,
                   help="time exit, in strategy-timeframe bars")
    v.add_argument("--limit-fill", choices=("touch", "penetrate"), default="touch")
    v.add_argument("--limit-valid", type=int, default=12,
                   help="bars a limit order stays live when the strategy sets none")
    v.add_argument("--holdout", type=float, default=0.25,
                   help="fraction of the history judged as unseen, from the end")
    v.add_argument("--draws", type=int, default=30, help="coin-flip control draws")
    v.add_argument("--bootstrap", type=int, default=1000)
    v.add_argument("--seed", type=int, default=7, help="random seed for the controls")
    v.add_argument("--no-probes", action="store_true",
                   help="skip the entry-delay, doubled-cost, limit-fill and parameter checks")
    v.add_argument("--param-nudge", type=float, default=0.2,
                   help="parameter check: move each numeric setting this fraction either way "
                        "(0 = off)")
    r.add_argument("--out", help="folder for trades.csv, gates.csv, summary.json, report.html")
    r.add_argument("--strict", action="store_true",
                   help="exit with code 1 unless the verdict is PASS")
    r.set_defaults(fn=cmd_run)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
