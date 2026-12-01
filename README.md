# edgeproof

[![tests](https://github.com/madlyhayhay/edgeproof/actions/workflows/tests.yml/badge.svg)](https://github.com/madlyhayhay/edgeproof/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2B4C6F)
[![License: MIT](https://img.shields.io/badge/license-MIT-2B4C6F)](LICENSE)

**A backtester built to tell you when your strategy has no edge.**

![edgeproof failing a strategy that made +132%](docs/images/verdict-fake-edge.png)

<sub>A long-only breakout that returned +132%, with a 1.39 profit factor, and beat a
coin flip at z = 4.5. It still fails: with the market's trend removed it loses
money. It only made money because the market went up.</sub>

Most backtesters answer *"did this make money on this history?"* edgeproof
also answers the question that matters: *"is that evidence of an edge, or an
accident of this particular history?"* It runs your strategy through a battery
of tests aimed at the specific ways backtests mislead, and gives a verdict:
**PASS**, **FRAGILE** or **FAIL** - with the reason in plain English.

- Load your own data: MT4/MT5, TradingView, Dukascopy, HistData or any CSV/parquet
- Enter your broker's spread, commission, slippage, swap, contract size, leverage and lot rules
- Use a built-in strategy or drop your own Python file into `my_strategies/`
- Dashboard in the browser, or the command line

It grew out of months of research on intraday gold and index strategies, in
which almost every rule that looked profitable turned out not to be - and the
reasons were mostly mechanical. Each of those reasons became a test.

---

## Quick start

```bash
git clone https://github.com/madlyhayhay/edgeproof.git
cd edgeproof
python -m venv .venv
```

Activate it - Windows: `.venv\Scripts\activate`, macOS/Linux: `source .venv/bin/activate` - then:

```bash
pip install -e ".[dashboard]"
streamlit run app.py
```

The dashboard opens in your browser. Python 3.10 or newer.

### Start with the examples

The landing page has three one-click examples - a real edge, a fake one and
no edge at all - so you can see a full result before loading anything.

They run on **demo markets**: invented prices where the
right answer is known in advance, so you can see what each verdict looks like
before trusting it with your own strategy:

| Demo market | What is in it | Try | Expected |
|---|---|---|---|
| Random walk | nothing - prices are unpredictable | any strategy | **FAIL** |
| Trending | a strong upward drift and nothing else | Donchian, *long only*, H1 | profitable, beats a coin flip - and still **FAIL** |
| Planted trends | hidden trends that persist for hours | Donchian, H1 | **PASS** |

The trending market is the important one. A long-only rule there makes money
and beats the random-direction control, so it looks like a real edge. It is
not: it only made money because the market went up. The *drift-free* gate is
the one that catches it - and this is the most common way a backtest fools
people.

---

## Using your own data

Export price history from your platform and either upload it in the dashboard
or put it in the `data/` folder (no size limit, and ignored by git).

**One file per symbol.** The symbol is read from the start of the file name -
`XAUUSD_M1_2020.csv` becomes `XAUUSD` - and a matching broker preset is
selected when there is one.

### Formats recognised automatically

| Source | Looks like |
|---|---|
| MetaTrader 5 | `<DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>`, tab-separated |
| MetaTrader 4 | `2024.01.02,00:00,1.1000,1.1010,1.0990,1.1005,123` with no header |
| TradingView | `time,open,high,low,close,Volume` with unix seconds or ISO dates |
| Dukascopy | `Gmt time,Open,High,Low,Close,Volume` with `02.01.2024 00:00:00.000` |
| HistData | `20240102 000000;1.1;1.2;1.0;1.1;0` - semicolons, no header |
| Anything else | a time column plus open/high/low/close, any capitalisation, CSV or parquet |

Duplicate timestamps are removed and bars whose high/low don't contain their
open/close are repaired - both are counted and shown in the **Data** tab,
because a lot of them means the export has a problem.

**Use the finest data you have.** Strategies can run on M1 up to D1, but stops,
targets and limit orders are always resolved on the bars you loaded. With M1
data that is accurate; with H1 data, a bar that touches both your stop and your
target has to be counted as a loss, and the Data tab tells you how often that
happened.

### The timezone setting matters

Broker exports are almost never in UTC. **Most MT4/MT5 brokers run their server
clock at New York time + 7 hours**, so the trading day starts at midnight
server time all year - choose *Broker server time (New York + 7h)* for those.
TradingView and Dukascopy exports are usually UTC.

Getting this wrong shifts every time-of-day rule by hours and silently changes
the result. For gold, US indices and FX, the **Data** tab checks it for you:
those markets go quiet at 17:00 New York every weekday, and if your setting is
right, that quiet hour lines up in every month.

---

## Broker and symbol settings

| Setting | What it is |
|---|---|
| Spread | In price units: gold 0.20 = 20 cents, EURUSD 0.00008 = 0.8 pips. Longs buy the ask and sell the bid; shorts the reverse. |
| Commission / lot | Round turn, per 1.0 lot, in your account currency. |
| Slippage | Price units, always against you, on market entries, stop exits and time exits. |
| Swap long / short | Per lot per night, account currency; negative means you pay. Wednesday is charged three times. |
| Contract size | Units in 1.0 lot - FX 100,000, gold 100 oz, most index CFDs 1. |
| Leverage | 1:N. See below. |
| Min lot, lot step, max lot | Your broker's position size rules. |
| Quote → account | Converts P&L to your account currency. 1.0 when they match; USDJPY with a USD account is about 1/150. |
| Prices are | `bid` for MT4/MT5 exports; `mid` for many other vendors. |
| Use the file's spread | Shown when your file has a spread column (MT5 exports do). Every fill and stop then pays the spread of its own bar, with the Spread above as the minimum. |

Presets for gold, major FX pairs, US indices and BTC give typical retail
values to start from. **Check them against your own broker** - spreads and
contract sizes vary a lot between brokers and account types.

### What leverage actually does

Leverage never changes what a trade earns in R (multiples of the stop
distance). What it does is **cap how big a position you may open**: margin is
notional ÷ leverage, so a trade whose risk-based size needs more margin than
you have is cut down to what fits. Minimum lot sizes work the other way - a
tight stop on a small account can call for less than your broker's minimum
lot, and the trade is either skipped or taken over-sized. The **Account** tab
counts both, and shows the most leverage any trade would have needed. On small
accounts these two often decide more than the strategy does.

![The Account tab: equity, drawdown and sizing](docs/images/account-real-edge.png)

---

## The verdict

Every run is scored against these gates. All must pass for a **PASS**.

![The gate list for a strategy that passes](docs/images/gates-real-edge.png)

| Gate | What it catches |
|---|---|
| No peeking at future bars | Re-runs the strategy with the data cut short. A signal that changes when later bars are removed was using information it couldn't have had. The most common bug in hand-written strategies. |
| Enough trades | At least 30. Below that, the average is mostly noise. |
| Profitable after costs | Mean R > 0 after spread, commission, slippage and swap. |
| Beats a coin flip | The same entries and the same stop/target distances, but the direction chosen at random, many times. If the strategy can't beat that, its direction call carries no information. |
| Survives drift removal | Each calendar year's average trend is removed from the prices and the strategy is **re-run from scratch**. Must still be profitable, with 95% confidence. This is the gate that catches strategies that only made money because the market rose or fell - and the other gates are easily fooled by those. |
| Not one lucky run | Whole days of trades are resampled 1,000 times; the 5th percentile of the average must stay above zero. |
| Not carried by a few big wins | The best 5% of trades are capped at the size of an ordinary good trade. If the profit disappears, it depended on a few outsized wins. |
| Works in both halves | Profitable in the first and second half of the history. |
| Holds up on the latest data | The most recent 25%, treated as unseen - positive both as traded and with the drift removed. *If you tuned the strategy while looking at this period, the gate means nothing.* |
| Works across markets | When several symbols are loaded: positive on at least two thirds. |

A strategy that passes every gate but trips a robustness probe is marked
**FRAGILE**:

| Probe | Warning when |
|---|---|
| Entering late | Entering one bar late cuts the result by more than half - possible lookahead, or an effect too fast to trade in practice. |
| Doubled costs | It loses money with spread, commission and slippage doubled. |
| Limit fills | For limit orders: it stops working when price must trade *through* the limit rather than merely touch it. |

**The parameter check.** Each numeric setting is also moved 20% down and up -
lookback 20 becomes 16 and 24 - and the plain backtest re-run. A real effect is
a broad hill: the neighbours do about as well. A rule tuned to this history is
a spike, and when a nudge loses more than half the result you get a note
saying so, with the full picture in the Robustness tab. For now it informs and
does not change the verdict: on the demo markets the real edges stay positive
under every nudge, but its false-alarm rate has not been calibrated like the
gates' yet.

**A PASS is not a promise.** It means the result is unlikely to be one of the
known mechanical illusions, and the strategy is worth forward-testing on
demo or very small size. Markets change; an edge that was real can stop.

### How strict is it?

The gates are tested on the demo markets, where the right answer is known:
random walks (no edge), a trending market (profit is pure drift), random
entries on the planted-trend market (profit comes from the bracket, not the
entry), and trend-following on planted trends (a real edge). The test suite
checks each case; `examples/calibrate_gates.py` measures pass rates across many
seeds. By construction the drift-free and coin-flip gates are one-sided 95%
tests, so a strategy with no real edge that fools every other gate still gets
through about 1 time in 20 - which is why the holdout and forward-testing
still matter.

Measured over 20 seeds per case:

| Case | Should | PASS rate | Mean R |
|---|---|---|---|
| Random walk, four different strategies | fail | 0% | -0.03 to -0.05 |
| Trending market, long-only rules | fail | 0% and 5% | +0.19 to +0.22 |
| Planted trends, random entries | fail | 10% | +0.06 |
| Planted trends, trend-following (three rules) | pass | 95-100% | +0.11 to +0.36 |

Overall: **2.1% of 140 no-edge runs passed; 98.3% of 60 real-edge runs passed.**
Note how profitable the trending-market rules look - +0.2R a trade - while
having no edge at all.

You can reproduce these numbers - or check a change you've made to the gates -
with `python examples/calibrate_gates.py`.

---

## Writing your own strategy

Copy `my_strategies/example_rsi.py`, rename the class, and restart the
dashboard - every file in `my_strategies/` is loaded automatically.

```python
from edgeproof import Param, Strategy, market_signals

class MyStrategy(Strategy):
    name = "My strategy"
    timeframe = "H1"
    params = (Param("length", 20, 2, 500, 1, help="Lookback in bars."),)

    def generate(self, bars):
        # bars: open, high, low, close, atr - indexed by each bar's open time (UTC)
        fast = bars["close"].rolling(self.p.length).mean()
        direction = (bars["close"] > fast).astype(int) - (bars["close"] < fast).astype(int)
        return market_signals(bars, direction.diff().clip(-1, 1).fillna(0),
                              stop_atr=2.0, target_r=2.0)
```

**The one rule:** a decision on bar *i* may only use bars 0 to *i*. Use
`.shift(1)` for "the previous N bars" and never `.shift(-1)`. If you get it
wrong, the *No peeking at future bars* gate will tell you.

A signal is a decision at a bar's **close**; the engine fills it at the next
bar's open at the earliest. `market_signals` covers market orders with an ATR
stop and an R target. For limit orders or structural stops, return the signal
table yourself - the columns are documented in
[`edgeproof/strategy.py`](edgeproof/strategy.py), and the Quasimodo strategy in
[`edgeproof/strategies/builtin.py`](edgeproof/strategies/builtin.py) is a full
example.

---

## Command line

```bash
edgeproof list
```

```bash
edgeproof demo --kind trending --out data/DEMO_TRENDING.csv
```

```bash
edgeproof run --data data/XAUUSD_M1.csv --tz NY+7 --strategy donchian --param lookback=20 --tf H1 --out results/
```

`run` prints the verdict and every gate, and writes `trades.csv`, `gates.csv`,
`summary.json` and an HTML report to `--out`. Pass `--data` several times to
test across markets. `edgeproof run --help` lists every broker, account and
validation option.

- **Broker settings.** Like the dashboard, each file gets the preset that
  matches its symbol (`XAUUSD_M1.csv` → gold), so several markets in one run
  each get their own contract size and costs. `--preset gold` (or `XAUUSD`, or
  the full name) forces one preset for every file; `--spread`, `--commission`
  and the other broker flags override single values on top. A run with no
  costs at all prints a warning.
- **Parameters are checked.** `--param lookback=1` or `--param long_only=flase`
  stops with an error instead of running something you did not ask for.
- **Per-bar spread.** `--file-spread` uses the spread column of MT5 exports,
  with the preset or `--spread` value as the minimum.
- **Scripts and CI.** `--strict` makes the exit code 1 unless the verdict is
  **PASS** - the output files are still written first.

The dashboard has the same exports: after a run, download the HTML report,
`summary.json`, the gate table or the trades from the buttons under the verdict.

---

## How the simulation works

These rules are deliberately conservative. Each one exists because ignoring it
produced a fake edge at some point.

1. **A decision at a bar's close fills at the next bar's open**, never at the
   signal bar's own close.
2. **Spread is paid on the correct side.** Longs buy the ask and sell the bid.
   A short's stop is hit when the *ask* reaches it.
3. **If one bar contains both the stop and the target, the stop counts** - the
   order inside a bar is unknowable. How often this happened is reported.
4. **A gap through the stop fills at the open**, worse than the stop.
5. **Limit orders fill only when price trades to them** on the right side of
   the spread. On the bar a limit fills, only the stop is checked.
6. **One position at a time** per symbol; signals during an open trade are
   skipped.
7. **Holding time is counted in bars** of the strategy timeframe, so weekends
   don't eat into it.

Every rule has a hand-worked test in [`tests/test_engine.py`](tests/test_engine.py).

### Limitations

- **Bar-based, not tick-based.** What happened inside a bar is unknown; the
  conservative assumption is used.
- **Constant spread, unless your file records it.** Real spreads widen around
  news and the daily rollover. MT5 exports record each bar's spread: turn on
  *Use the file's spread* (`--file-spread` on the command line) and each trade
  pays the spread of the bars it trades on. MetaTrader writes it in points, and
  the point is read from the prices' decimals - the Data tab shows how it was
  read, so check it. Otherwise, use slippage and the doubled-cost probe to allow
  for it.
- **One position at a time per symbol**, and each symbol gets its own account
  in the Account tab - there is no portfolio-level margin across symbols.
- **Fixed currency conversion and an approximate swap** (one rollover per
  weekday at 22:00 UTC, triple on Wednesday).
- **No partial fills, requotes or mid-trade margin calls.**
- **Passing the gates is not a forecast.** See *The verdict*.

---

## Project layout

```
app.py                     the dashboard
edgeproof/
  data.py                  loading, timezones, resampling, clock check
  market.py                broker and symbol settings, presets
  strategy.py              the strategy interface
  engine.py                fills and exits
  account.py               sizing, leverage, margin, equity
  validate.py              the gates and probes
  report.py                summary.json, gate/trade tables, the HTML report
  synthetic.py             demo markets with known answers
  strategies/builtin.py    example strategies
  cli.py                   command line
my_strategies/             your strategies - loaded automatically
data/                      your price files - ignored by git
examples/calibrate_gates.py
tests/
```

## Contributing

Bug reports with a few lines of a data file that won't load are especially
welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

edgeproof is a research tool, not financial advice. Trading leveraged
products such as CFDs and FX carries a high risk of losing money quickly.
Past performance - simulated or real - does not guarantee future results.

## License

[MIT](LICENSE)
