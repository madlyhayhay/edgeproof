"""edgeproof dashboard.

    streamlit run app.py

Load price data (your own exports, files in ./data, or a demo market), set
your broker's spread, costs and leverage, pick a strategy and run it through
the gate battery.
"""

from __future__ import annotations

import html
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from edgeproof import plots, report
from edgeproof.account import AccountConfig, simulate
from edgeproof.data import TIMEZONES, TIMEFRAMES, clock_check, load_prices, tf_minutes
from edgeproof.engine import EngineConfig
from edgeproof.market import PRESETS, MarketSpec, guess_preset
from edgeproof.strategies import available
from edgeproof.synthetic import KINDS, make_demo
from edgeproof.validate import ValidationConfig, evaluate

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
USER_DIR = ROOT / "my_strategies"

st.set_page_config(page_title="edgeproof", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
}
h1, h2, h3 { letter-spacing: -0.01em; text-wrap: balance; }
.ep-num, .ep-tile .v, .ep-gate .val { font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums; }
.ep-brand { display:flex; align-items:baseline; gap:.6rem; margin-bottom:.15rem; }
.ep-brand .mark { font-weight:700; font-size:1.9rem; letter-spacing:-.03em; color:#1B2430; }
.ep-brand .mark b { color:#2B4C6F; }
.ep-brand .tag { color:#5B6774; font-size:.98rem; }
.ep-verdict { border-radius:10px; padding:1.05rem 1.2rem; margin:.4rem 0 1rem 0;
  border:1px solid; display:grid; grid-template-columns:auto 1fr; gap:.35rem 1.2rem; align-items:start; }
.ep-verdict .label { font-family:'IBM Plex Mono', monospace; font-weight:500; font-size:1.55rem;
  letter-spacing:.04em; grid-row: span 2; padding-top:.1rem; }
.ep-verdict .head { font-weight:600; font-size:1.02rem; }
.ep-verdict ul { margin:.1rem 0 0 1.1rem; padding:0; font-size:.93rem; }
.ep-verdict.PASS { background:#EEF6F1; border-color:#B5D9C4; } .ep-verdict.PASS .label { color:#1E7A4C; }
.ep-verdict.FRAGILE { background:#FBF4E8; border-color:#E8CF9F; } .ep-verdict.FRAGILE .label { color:#9A6414; }
.ep-verdict.FAIL { background:#FBEFEE; border-color:#EBC0BC; } .ep-verdict.FAIL .label { color:#B3261E; }
.ep-verdict.NOT { background:#F1F3F5; border-color:#D5DAE0; } .ep-verdict.NOT .label { color:#5B6774; }
section[data-testid="stSidebar"] { min-width: 370px; }
.ep-tiles { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.6rem; margin:.2rem 0 .8rem 0; }
@media (max-width: 900px) { .ep-tiles { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.ep-tile { border:1px solid #E3E7EB; border-radius:8px; padding:.6rem .8rem; background:#FFFFFF; }
.ep-tile .k { color:#5B6774; font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; }
.ep-tile .v { font-size:1.28rem; font-weight:500; color:#1B2430; margin-top:.15rem; }
.ep-tile .s { color:#5B6774; font-size:.78rem; margin-top:.1rem; }
.ep-gate { display:grid; grid-template-columns:5.2rem minmax(10rem,1.1fr) minmax(9rem,1fr) minmax(9rem,1fr);
  gap:.9rem; align-items:start; padding:.7rem .2rem; border-bottom:1px solid #E3E7EB; }
.ep-gate .chip { font-family:'IBM Plex Mono', monospace; font-size:.74rem; font-weight:500;
  border-radius:999px; padding:.16rem .55rem; text-align:center; letter-spacing:.05em; }
.ep-gate .chip.y { background:#E3F2EA; color:#1E7A4C; } .ep-gate .chip.n { background:#F8E1DF; color:#B3261E; }
.ep-gate .chip.na { background:#ECEFF2; color:#5B6774; }
.ep-gate .name { font-weight:600; } .ep-gate .why { color:#5B6774; font-size:.84rem; margin-top:.2rem; line-height:1.4; }
.ep-gate .val { font-size:.88rem; } .ep-gate .rule { color:#5B6774; font-size:.84rem; }
.ep-note { color:#5B6774; font-size:.88rem; }
@media (max-width: 760px) { .ep-gate { grid-template-columns:4.6rem 1fr; } .ep-gate .rule { grid-column:2; } }
</style>
""", unsafe_allow_html=True)


def chart(fig) -> None:
    try:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False, max_entries=16)
def _load_upload(name: str, raw: bytes, tz: str):
    return load_prices(name, source_tz=tz, raw=raw)


@st.cache_data(show_spinner=False, max_entries=16)
def _load_path(path: str, mtime: float, tz: str):
    return load_prices(path, source_tz=tz)


@st.cache_data(show_spinner=False, max_entries=8)
def _load_demo(kind: str, years: float, seed: int):
    return make_demo(kind, years=years, seed=seed)


_SPEC_FIELDS = [f.name for f in fields(MarketSpec) if f.name != "symbol"]


def _state_value(spec: MarketSpec, f: str):
    # number_input refuses an int in session state next to float bounds
    v = getattr(spec, f)
    return v if isinstance(v, (str, bool)) else float(v)


def _apply_preset(sym: str) -> None:
    spec = PRESETS[st.session_state[f"preset_{sym}"]]
    for f in _SPEC_FIELDS:
        st.session_state[f"spec_{sym}_{f}"] = _state_value(spec, f)


def _ensure_spec_state(sym: str, demo: bool) -> None:
    if f"preset_{sym}" in st.session_state:
        return
    if demo:
        base = MarketSpec(sym, spread=0.01, slippage=0.002, contract_size=100, leverage=30,
                          min_lot=0.01, lot_step=0.01, max_lot=100)
        st.session_state[f"preset_{sym}"] = "Custom"
    else:
        key = guess_preset(sym)
        st.session_state[f"preset_{sym}"] = key
        base = PRESETS[key]
    for f in _SPEC_FIELDS:
        st.session_state[f"spec_{sym}_{f}"] = _state_value(base, f)


def _spec_for(sym: str) -> MarketSpec:
    vals = {f: st.session_state[f"spec_{sym}_{f}"] for f in _SPEC_FIELDS}
    return MarketSpec(symbol=sym, **vals)


#: One-click examples on the demo markets, also reachable as ?example=<key>:
#: key -> (demo market, Donchian parameters, label)
EXAMPLES = {
    "edge": ("momentum", dict(), "A real edge: trend-following on persistent trends"),
    "fake": ("trending", dict(long_only=True), "A fake edge: long-only in a market that only rises"),
    "none": ("random_walk", dict(), "No edge: the same rule on a random walk"),
}
_EX_STRATEGY = "Donchian channel breakout"

# Opening an example sets the sidebar to match it, so it can be tweaked and re-run.
_wanted = st.query_params.get("example")
if _wanted in EXAMPLES and st.session_state.get("_synced") != _wanted:
    _kind, _kw, _ = EXAMPLES[_wanted]
    st.session_state.update({"source": "Demo market", "demo_kind": _kind,
                             "strategy_name": _EX_STRATEGY, "tf_DonchianBreakout": "H1",
                             "p_DonchianBreakout_long_only": _kw.get("long_only", False),
                             "_synced": _wanted})

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("### 1 · Data")
source = st.sidebar.radio("Source", ["Demo market", "Upload files", "Files in the data/ folder"],
                          label_visibility="collapsed", key="source")
datasets = []
is_demo = source == "Demo market"
load_errors = []

if is_demo:
    kind = st.sidebar.selectbox("Demo market", list(KINDS), key="demo_kind",
                                format_func=lambda k: KINDS[k]["label"])
    c1, c2 = st.sidebar.columns(2)
    years = c1.number_input("Years", 1.0, 6.0, 3.0, 0.5)
    seed = c2.number_input("Seed", 1, 10_000, 1, 1)
    with st.spinner("Generating demo market..."):
        datasets.append(_load_demo(kind, float(years), int(seed)))
    st.sidebar.caption("Invented prices with a known answer - see the README.")
else:
    tz_label = st.sidebar.selectbox(
        "Timezone of the timestamps in your file(s)", list(TIMEZONES) + ["Other (type below)"],
        help="MT4/MT5 exports are in broker server time, which for most brokers is New York + 7 "
             "hours. TradingView and Dukascopy exports are usually UTC. Getting this wrong shifts "
             "every time-of-day rule; the Data tab checks it for you.")
    tz = TIMEZONES.get(tz_label) or st.sidebar.text_input("IANA name or UTC+N", "UTC")
    if source == "Upload files":
        files = st.sidebar.file_uploader(
            "Price files", type=["csv", "txt", "tsv", "gz", "parquet"], accept_multiple_files=True,
            help="One file per symbol. Any timeframe from 1 minute up. The finest data you have "
                 "gives the most reliable stop/target resolution.")
        for f in files or []:
            try:
                datasets.append(_load_upload(f.name, f.getvalue(), tz))
            except Exception as exc:  # noqa: BLE001
                load_errors.append(f"{f.name}: {exc}")
    else:
        DATA_DIR.mkdir(exist_ok=True)
        found = sorted(p for p in DATA_DIR.iterdir()
                       if p.suffix.lower() in (".csv", ".txt", ".tsv", ".gz", ".parquet"))
        pick = st.sidebar.multiselect("Files", [p.name for p in found],
                                      default=[p.name for p in found][:1],
                                      help=f"Put files in {DATA_DIR} - no size limit.")
        for name in pick:
            p = DATA_DIR / name
            try:
                datasets.append(_load_path(str(p), p.stat().st_mtime, tz))
            except Exception as exc:  # noqa: BLE001
                load_errors.append(f"{name}: {exc}")
        if not found:
            st.sidebar.caption(f"No files yet. Drop CSV or parquet files into `{DATA_DIR.name}/`.")

symbols = [d.symbol for d in datasets]
if len(set(symbols)) != len(symbols):           # two files, same inferred symbol
    for i, d in enumerate(datasets):
        d.symbol = f"{d.symbol}_{i + 1}"
    symbols = [d.symbol for d in datasets]
for s in symbols:
    _ensure_spec_state(s, is_demo)

st.sidebar.markdown("### 2 · Broker & symbol")
if symbols:
    sym = st.sidebar.selectbox("Settings for", symbols) if len(symbols) > 1 else symbols[0]
    st.sidebar.selectbox("Start from preset", list(PRESETS), key=f"preset_{sym}",
                         on_change=_apply_preset, args=(sym,),
                         help="Typical retail values. They differ between brokers and account "
                              "types - check yours.")
    k = f"spec_{sym}_"
    c1, c2 = st.sidebar.columns(2)
    c1.number_input("Spread", min_value=0.0, format="%.5f", key=k + "spread",
                    help="In price units. Gold 0.20 = 20 cents. EURUSD 0.00008 = 0.8 pips.")
    c2.number_input("Commission / lot", min_value=0.0, format="%.2f", key=k + "commission_per_lot",
                    help="Round turn, account currency, per 1.0 lot.")
    c1.number_input("Slippage", min_value=0.0, format="%.5f", key=k + "slippage",
                    help="Price units, against you, on market entries and stop exits.")
    c2.number_input("Leverage 1:", min_value=1.0, step=1.0, format="%.0f", key=k + "leverage")
    c1.number_input("Contract size", min_value=0.0001, format="%.4g", key=k + "contract_size",
                    help="Units per 1.0 lot: FX 100,000, gold 100 oz, most index CFDs 1.")
    c2.selectbox("Prices are", ["bid", "mid"], key=k + "price_is",
                 help="MT4/MT5 exports are bid prices. Most other vendors are bid or mid.")
    d_sym = next((d for d in datasets if d.symbol == sym), None)
    if d_sym is not None and "spread" in d_sym.bars:
        rs = d_sym.report
        st.sidebar.checkbox(
            "Use the file's spread, bar by bar", key=k + "use_file_spread",
            help=f"This file records each bar's spread (read as {rs.spread_unit}: median "
                 f"{rs.spread_median:.6g}, 1% of bars wider than {rs.spread_p99:.6g}). Spreads "
                 "widen at the daily rollover and around news. With this on, every fill and "
                 "every stop pays the spread of its own bar, and the Spread above is the minimum.")
    with st.sidebar.expander("Lots, swap & currency"):
        a, b = st.columns(2)
        a.number_input("Min lot", min_value=0.0001, format="%.4g", key=k + "min_lot")
        b.number_input("Lot step", min_value=0.0001, format="%.4g", key=k + "lot_step")
        a.number_input("Max lot", min_value=0.01, format="%.4g", key=k + "max_lot")
        b.number_input("Quote → account", min_value=0.0, format="%.6g", key=k + "quote_to_account",
                       help="1.0 when the price is quoted in your account currency. USDJPY with a "
                            "USD account: about 1/150.")
        a.number_input("Swap long / lot / night", format="%.2f", key=k + "swap_long")
        b.number_input("Swap short / lot / night", format="%.2f", key=k + "swap_short")

st.sidebar.markdown("### 3 · Account")
a1, a2 = st.sidebar.columns(2)
balance = a1.number_input("Starting balance", 100.0, 1e9, 10_000.0, 500.0)
sizing = a2.selectbox("Sizing", ["Risk-based", "Fixed lots"],
                      help="Risk-based: each trade sized so its stop costs a set % of equity.")
if sizing == "Risk-based":
    risk_pct = a1.number_input("Risk %", 0.05, 20.0, 1.0, 0.25)
    lots = 0.1
else:
    lots = a1.number_input("Lots", 0.01, 1000.0, 0.10, 0.01)
    risk_pct = 1.0
min_lot_policy = a2.selectbox("Below min lot", ["skip", "round_up"],
                              help="When the risk-based size is smaller than the broker's minimum "
                                   "lot: skip the trade, or take the minimum and risk more.")

st.sidebar.markdown("### 4 · Strategy")
strategies, strat_errors = available([USER_DIR])
names = list(strategies)
if st.session_state.get("strategy_name") not in names:
    st.session_state["strategy_name"] = names[0]
sname = st.sidebar.selectbox("Strategy", names, key="strategy_name")
SCls = strategies[sname]
st.sidebar.caption(SCls.description)
base_tf = max((d.timeframe_minutes for d in datasets if np.isfinite(d.timeframe_minutes)), default=1)
tf_opts = [t for t in TIMEFRAMES if tf_minutes(t) >= base_tf * 0.9] or ["H1"]
default_tf = SCls.timeframe if SCls.timeframe in tf_opts else tf_opts[0]
# one timeframe memory per strategy, starting at that strategy's own default
tf_key = f"tf_{SCls.__name__}"
if st.session_state.get(tf_key) not in tf_opts:
    st.session_state[tf_key] = default_tf
timeframe = st.sidebar.selectbox("Timeframe", tf_opts, key=tf_key)
values = {}
for p in SCls.params:
    # Defaults go into session state, never into the widget call, so an example
    # (or anything else) can set a value without Streamlit's double-default warning.
    key = f"p_{SCls.__name__}_{p.name}"
    st.session_state.setdefault(key, p.default)
    label = p.name.replace("_", " ")
    tip = p.help or None
    if p.choices:
        values[p.name] = st.sidebar.selectbox(label, list(p.choices), key=key, help=tip)
    elif isinstance(p.default, bool):
        values[p.name] = st.sidebar.checkbox(label, key=key, help=tip)
    elif isinstance(p.default, int):
        values[p.name] = st.sidebar.number_input(
            label, min_value=int(p.min) if p.min is not None else None,
            max_value=int(p.max) if p.max is not None else None,
            step=int(p.step or 1), key=key, help=tip)
    else:
        values[p.name] = st.sidebar.number_input(
            label, min_value=float(p.min) if p.min is not None else None,
            max_value=float(p.max) if p.max is not None else None,
            step=float(p.step) if p.step else None, key=key, help=tip)
with st.sidebar.expander("Execution"):
    max_hold = st.number_input("Max bars in a trade", 1, 10_000, 48, 1,
                               help="Time exit, counted in strategy-timeframe bars.")
    limit_valid = st.number_input("Limit orders live for (bars)", 1, 10_000, 12, 1,
                                  help="Used when a strategy does not set its own.")
    limit_fill = st.selectbox("Limit fill", ["touch", "penetrate"],
                              help="'touch' fills when price reaches the limit; 'penetrate' needs "
                                   "price to trade 0.1 ATR through it.")

st.sidebar.markdown("### 5 · Validation")
v1, v2 = st.sidebar.columns(2)
holdout = v1.number_input("Holdout %", 10, 50, 25, 5,
                          help="The most recent part of the data, judged separately.")
draws = v2.number_input("Control draws", 5, 2000, 30, 5,
                        help="Coin-flip re-runs of your trades. More draws give a steadier "
                             "test and cost almost nothing.")
boot = v1.number_input("Bootstrap reps", 200, 5000, 1000, 100)
probes = v2.checkbox("Robustness probes", True, help="Entry delay, doubled costs, limit fill.")

try:
    run = st.sidebar.button("Run", type="primary", disabled=not datasets, width="stretch")
except TypeError:                                  # Streamlit before width= on buttons
    run = st.sidebar.button("Run", type="primary", disabled=not datasets,
                            use_container_width=True)


# ------------------------------------------------------------------ main
st.markdown('<div class="ep-brand"><span class="mark">edge<b>proof</b></span>'
            '<span class="tag">a backtester that tells you when there is no edge</span></div>',
            unsafe_allow_html=True)
for e in load_errors:
    st.error(e)
for e in strat_errors:
    st.warning(f"Could not load a strategy from my_strategies/ - {e}")

def _data_info(datasets_, demo: bool) -> list:
    """What the Data tab shows for a run, captured when it ran: the load report
    and, for intraday broker data, the clock check."""
    info = []
    for d in datasets_:
        r = d.report
        cc = None
        if not demo and np.isfinite(r.timeframe_minutes) and r.timeframe_minutes <= 60:
            cc = clock_check(d.bars)
        info.append((d.symbol, r, cc))
    return info


def _run(datasets_, strat, tf, specs, cfg, vcfg, acfg, example=None, fingerprint=None,
         demo=False) -> None:
    try:
        bar = st.progress(0.0, "Starting")
        res = evaluate(datasets_, strat, tf, specs, cfg, vcfg,
                       progress=lambda f, m: bar.progress(f, m))
        bar.empty()
        accounts = {s: simulate(res.trades[res.trades["symbol"] == s], specs[s], acfg)
                    for s in specs}
        st.session_state["result"] = dict(res=res, accounts=accounts, strat=repr(strat),
                                          tf=tf, specs=specs, example=example,
                                          fingerprint=fingerprint,
                                          data_info=_data_info(datasets_, demo))
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}")


def _run_example(key: str) -> None:
    from edgeproof.strategies.builtin import DonchianBreakout
    kind, kw, _ = EXAMPLES[key]
    d = _load_demo(kind, 3.0, 1)
    spec = MarketSpec(d.symbol, spread=0.01, slippage=0.002, contract_size=100, leverage=30)
    _run([d], DonchianBreakout(**kw), "H1", {d.symbol: spec}, EngineConfig(),
         ValidationConfig(), AccountConfig(), example=key, demo=True)


# Everything the sidebar feeds into a run. A shown result whose fingerprint
# differs was made with other settings, and says so.
fingerprint = repr((
    [(d.symbol, d.report.source, d.report.rows_kept, str(d.report.start), str(d.report.end))
     for d in datasets],
    sname, sorted(values.items()), timeframe,
    [(s, sorted(_spec_for(s).as_dict().items())) for s in symbols],
    max_hold, limit_valid, limit_fill, holdout, draws, boot, probes,
    balance, sizing, risk_pct, lots, min_lot_policy,
))

if run and datasets:
    if "example" in st.query_params:       # your own run replaces the example for good
        del st.query_params["example"]
    specs = {d.symbol: _spec_for(d.symbol) for d in datasets}
    try:
        strat = SCls(**values)
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}")
        strat = None
    if strat is not None:
        _run(datasets, strat, timeframe, specs,
             EngineConfig(max_hold=int(max_hold), limit_valid=int(limit_valid),
                          limit_fill=limit_fill),
             ValidationConfig(holdout_frac=holdout / 100, control_draws=int(draws),
                              bootstrap_reps=int(boot), run_probes=probes),
             AccountConfig(balance=float(balance),
                           sizing="risk_pct" if sizing.startswith("Risk") else "fixed_lots",
                           risk_pct=float(risk_pct), lots=float(lots),
                           min_lot_policy=min_lot_policy),
             fingerprint=fingerprint, demo=is_demo)

wanted = st.query_params.get("example")
if wanted in EXAMPLES and not run and \
        (st.session_state.get("result") or {}).get("example") != wanted:
    _run_example(wanted)

result = st.session_state.get("result")


def tiles(items: list[tuple[str, str, str]]) -> None:
    body = "".join(f'<div class="ep-tile"><div class="k">{html.escape(k)}</div>'
                   f'<div class="v">{html.escape(v)}</div>'
                   f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in items)
    st.markdown(f'<div class="ep-tiles">{body}</div>', unsafe_allow_html=True)


if not result:
    st.markdown("#### How it works")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown(
            "1. **Load prices** - your broker's exports (MT4/MT5, TradingView, Dukascopy, any CSV "
            "or parquet with time/open/high/low/close), or a demo market.\n"
            "2. **Enter your broker's terms** - spread, commission, slippage, swap, contract size, "
            "leverage and lot rules.\n"
            "3. **Pick a strategy** - a built-in one, or your own file in `my_strategies/`.\n"
            "4. **Run.** You get the usual backtest, plus a verdict on whether the result is an "
            "edge or an accident of this particular history.")
        st.markdown(
            '<p class="ep-note">Start with the <b>Demo market</b>: the random walk shows what no '
            'edge looks like, the trending market shows a strategy that looks profitable and is '
            'not, and the momentum market shows what a real edge passing looks like.</p>',
            unsafe_allow_html=True)
    with c2:
        if datasets:
            d = datasets[0]
            chart(plots.price(d.bars, f"{d.symbol} - {d.report.rows_kept:,} {d.report.timeframe} bars"))
    st.markdown("#### Or see an example result first")
    cols = st.columns(len(EXAMPLES))
    for col, (key, (_, _, label)) in zip(cols, EXAMPLES.items()):
        if col.button(label, key=f"ex_{key}"):
            st.query_params["example"] = key
            st.rerun()
    st.stop()

if result.get("example"):
    st.info(f"Example: {EXAMPLES[result['example']][2]} (Donchian breakout, H1, demo market). "
            "Load your own data in the sidebar and press Run to replace it.")
elif result.get("fingerprint") and result["fingerprint"] != fingerprint:
    st.info("The sidebar has changed since this result was produced. It still shows the "
            "earlier settings - press **Run** to update it.")

res = result["res"]
accounts = result["accounts"]
v = res.verdict
cls = "NOT" if v.startswith("NOT") else v
heads = {"PASS": "Every gate passed - a candidate worth forward-testing, not a proven edge.",
         "FRAGILE": "Gates passed, but a robustness probe raised a warning.",
         "FAIL": "This result is not evidence of an edge.",
         "NOT": "Not enough trades to judge."}
items = "".join(f"<li>{html.escape(r)}</li>" for r in res.reasons)
st.markdown(f'<div class="ep-verdict {cls}"><div class="label">{html.escape(v)}</div>'
            f'<div class="head">{heads[cls]}</div><ul>{items}</ul></div>',
            unsafe_allow_html=True)
st.caption(f"{result['strat']} on {result['tf']} · {', '.join(result['specs'])}")


def _exports(result: dict) -> dict:
    """Downloadable files for a result, built once and kept with it."""
    if "exports" not in result:
        r, acc, strat, tf, specs = (result[k] for k in ("res", "accounts", "strat", "tf", "specs"))
        out = {"summary": report.summary_json(r, strat, tf, acc, specs).encode(),
               "gates": report.gates_frame(r).to_csv(index=False).encode(),
               "trades": report.trades_frame(r).to_csv(index=False).encode()}
        try:
            out["report"] = report.html_report(r, acc, strat, tf, specs).encode()
        except Exception:  # noqa: BLE001 - the other files are still worth having
            out["report"] = None
        result["exports"] = out
    return result["exports"]


files = _exports(result)
try:                                   # one tight row of buttons (Streamlit 1.46+)
    d1 = d2 = d3 = d4 = st.container(horizontal=True, gap="small")
except TypeError:
    d1, d2, d3, d4, _ = st.columns([1.15, 1.3, 1.0, 1.05, 6.0])
if files["report"] is not None:
    d1.download_button("Report (HTML)", files["report"], "edgeproof-report.html", "text/html",
                       key="dl_report", help="Verdict, gates, account results and charts in one "
                                             "page you can keep or share.")
d2.download_button("Summary (JSON)", files["summary"], "edgeproof-summary.json",
                   "application/json", key="dl_summary")
d3.download_button("Gates (CSV)", files["gates"], "edgeproof-gates.csv", "text/csv",
                   key="dl_gates")
d4.download_button("Trades (CSV)", files["trades"], "trades.csv", "text/csv", key="dl_trades")

tr = res.trades
n = len(tr)
wins = tr["r"][tr["r"] > 0].sum() if n else 0
losses = -tr["r"][tr["r"] < 0].sum() if n else 0
first_acct = next(iter(accounts.values())) if accounts else None
st0 = first_acct.stats if first_acct else {}
cut = sum(cnt for what, cnt in st0.get("status_counts", {}).items() if what != "taken") \
    if st0 else 0
tiles([
    ("Trades", f"{n:,}", f"{(tr['direction'] > 0).mean():.0%} long" if n else ""),
    ("Win rate", f"{(tr['r'] > 0).mean():.1%}" if n else "-", "after costs"),
    ("Average", f"{tr['r'].mean():+.3f} R" if n else "-", "per trade, net"),
    ("Profit factor", f"{wins / losses:.2f}" if losses else "-", "in R"),
    ("Net P&L", f"{st0.get('net_pnl', 0):+,.0f}" if st0 else "-",
     f"{st0.get('return_pct', 0):+.1f}% · {next(iter(accounts))}" if st0 else ""),
    ("Max drawdown", f"{st0.get('max_drawdown_pct', 0):.1f}%" if st0 else "-",
     "closed trades"),
    ("Worst dip", f"{st0.get('max_drawdown_incl_open', 0):,.0f}" if st0 else "-",
     "including open-trade losses"),
    ("Sized off", f"{cut:,}", "skipped or resized by lots/leverage"),
])

t_gates, t_equity, t_trades, t_robust, t_data = st.tabs(
    ["Gates", "Account", "Trades", "Robustness", "Data"])

with t_gates:
    rows = []
    for g in res.gates:
        chip = ("y", "PASS") if g.passed else (("na", "N/A") if g.passed is None else ("n", "FAIL"))
        rows.append(
            f'<div class="ep-gate"><div><span class="chip {chip[0]}">{chip[1]}</span></div>'
            f'<div><div class="name">{html.escape(g.name)}</div>'
            f'<div class="why">{html.escape(g.why)}</div></div>'
            f'<div class="val">{html.escape(g.value)}</div>'
            f'<div class="rule">{html.escape(g.rule)}</div></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)
    for note in res.notes:
        st.info(note)
    c1, c2 = st.columns(2)
    with c1:
        chart(plots.control_hist(res.control_means, res.mean_r))
    with c2:
        chart(plots.cumulative_r(tr, res.detrended, res.holdout_start))

with t_equity:
    syms = list(accounts)
    pick = st.selectbox("Account for", syms) if len(syms) > 1 else syms[0]
    acc = accounts[pick]
    s = acc.stats
    tiles([
        ("Final equity", f"{s['final_equity']:,.0f}", f"from {s['start_balance']:,.0f}"),
        ("Return", f"{s['return_pct']:+.1f}%",
         f"{s['cagr_pct']:+.1f}% a year" if np.isfinite(s.get('cagr_pct', np.nan)) else ""),
        ("Max drawdown", f"{s['max_drawdown_pct']:.1f}%", f"{s['max_drawdown']:,.0f} closed"),
        ("Worst incl. open", f"{s['max_drawdown_incl_open']:,.0f}", "deepest intra-trade dip"),
        ("Trades taken", f"{s['trades_taken']:,}", f"of {s['trades_signalled']:,} signalled"),
        ("Leverage needed", f"1:{s['max_leverage_needed']:.0f}" if np.isfinite(s['max_leverage_needed']) else "-",
         f"broker allows 1:{s['broker_leverage']:.0f}"),
        ("Losing streak", f"{s['longest_losing_streak']}", "longest, in trades"),
        ("Profit factor", f"{s['profit_factor']:.2f}" if np.isfinite(s["profit_factor"]) else "-",
         f"{s['win_rate']:.1%} of trades won" if np.isfinite(s["win_rate"]) else ""),
    ])
    chart(plots.equity(acc.equity, f"{pick} - account equity"))
    counts = pd.Series(s["status_counts"], name="trades").rename_axis("what happened").reset_index()
    st.markdown("**What happened to each signal**")
    table(counts, hide_index=True)
    st.markdown('<p class="ep-note">Leverage never changes what a trade earns in R. It caps how '
                'big a position you may open: a trade whose risk-based size needs more margin than '
                'you have is cut down. Minimum lot sizes work the other way - a tight stop on a '
                'small account can call for less than the broker allows. On small accounts these '
                'two decide more than the strategy does.</p>', unsafe_allow_html=True)

with t_trades:
    c1, c2 = st.columns([1, 1])
    with c1:
        chart(plots.r_hist(tr))
    with c2:
        if n:
            ex = tr["exit_reason"].value_counts()
            side = tr.assign(side=np.where(tr["direction"] > 0, "long", "short")) \
                .groupby("side")["r"].agg(["size", "mean"])
            st.markdown("**Exits**")
            table(ex.rename("trades").to_frame())
            st.markdown("**By side**")
            table(side.rename(columns={"size": "trades", "mean": "mean R"}).round(3))
    show = report.trades_frame(res)
    table(show.round({c: 4 for c in show.select_dtypes("number").columns}),
          hide_index=True, height=420)

with t_robust:
    p = res.probes
    c1, c2 = st.columns(2)
    with c1:
        labels = ["on time"] + [f"+{k} bar" for k in p.get("delay", {})]
        vals = [res.mean_r] + list(p.get("delay", {}).values())
        chart(plots.bars(labels, vals, "Entering late"))
    with c2:
        labels, vals = ["as set"], [res.mean_r]
        if p.get("cost") is not None:
            labels.append("costs x2")
            vals.append(p["cost"])
        if p.get("limit_fill") is not None:
            labels.append("limit: penetrate")
            vals.append(p["limit_fill"])
        chart(plots.bars(labels, vals, "Costs and fills"))
    if p.get("params"):
        chart(plots.param_check(p["params"], res.mean_r, p.get("param_nudge")))
        st.markdown('<p class="ep-note">A real effect is a broad hill: nudging a setting a '
                    'little barely moves the result. A rule tuned to this history is a spike - '
                    'move one setting slightly and the profit is gone.</p>',
                    unsafe_allow_html=True)
    if len(res.yearly):
        y = res.yearly.reset_index()
        chart(plots.bars([str(v) for v in y["year"]], list(y["mean_r"]), "By calendar year"))
    st.markdown("**By market**")
    table(res.per_symbol.round(4))
    dd = p.get("drift_long_minus_short") or {}
    if dd:
        st.markdown("**Detrend check** - always-long minus always-short on the same trades. "
                    "It should be near zero once the trend is removed.")
        table(pd.DataFrame(dd, index=["raw prices (R)", "trend removed (R)"]).T.round(4))

with t_data:
    for sym_, r, cc in result.get("data_info") or _data_info(datasets, is_demo):
        st.markdown(f"**{sym_}** - `{r.source}`")
        st.code(r.summary(), language=None)
        if cc is not None:
            if len(cc):
                off = cc[cc["offset_hours"] != 0]
                if len(off) == 0:
                    st.success("Clock check: the market's daily quiet hour sits at 17:00 New York "
                               "in every month - consistent with a correct timezone setting.")
                else:
                    st.warning(
                        f"Clock check: in {len(off)} of {len(cc)} months the quietest hour is not "
                        "17:00 New York. For gold, US indices and FX this usually means the "
                        "timezone setting is off by the hours shown (it can also be a broker "
                        "that genuinely trades through the break).")
                    table(off)
