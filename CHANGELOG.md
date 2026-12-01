# Changelog

## Unreleased

Both additions are opt-in or informational: with default settings every
verdict, gate value and trade is identical to 0.2.0 (checked trade by trade
against the 0.1.0 engine, bid and mid prices, market and limit orders, raw and
drift-free).

### Added

- **The spread of every bar, from your file.** MT5 exports record each bar's
  spread, which widens sharply at the daily rollover and around news; it used
  to be loaded and ignored. Turn on *Use the file's spread* in the dashboard
  (`--file-spread` on the command line) and every fill and every stop/target
  trigger uses the spread of its own bar - a short stopped at the rollover
  pays the rollover's ask. The spread you enter stays as the minimum, so a file
  that under-records spread can never make trading look cheaper than you said.
  MetaTrader's whole-number points are converted using the prices' decimals
  (gold 20 -> 0.20, EURUSD 8 -> 0.00008), and the Data tab shows how the column
  was read. The doubled-cost probe doubles the per-bar spread too.
- **Parameter check.** Every numeric setting is moved 20% down and up and the
  backtest re-run: a real effect is a broad hill, a tuned one a spike. Shown as
  a chart in the Robustness tab and the HTML report, printed by the command
  line, stored in `summary.json`, with a note when a nudge loses more than half
  the result. Informational until it is calibrated; `--param-nudge 0` (or
  `ValidationConfig(param_nudge=0)`) turns it off.
- **Dashboard tests.** `tests/test_app.py` runs the dashboard headless with
  Streamlit's test harness: the landing page, an example result with its four
  downloads, and the stale-result notice. The dashboard had no tests before.
- README screenshots retaken for the current dashboard.

### Fixed

- The trades table no longer warns under pandas 3 (it rounded the date
  columns along with the numbers).
- The download buttons sit in one tight row instead of spread across the page.

## 0.2.0

No gate was loosened or tightened: on the same data and seed, every verdict,
gate value and control draw is identical to 0.1.0 (checked byte for byte), so
the calibration numbers in the README still hold.

### Fixed

- **A market where the strategy never signals crashed the run.** Loading a
  second, short file - or any market a rule never fires on - raised
  `ValueError: cannot insert symbol, already exists`. The engine now returns an
  empty trade table with the same columns and types as one that traded.
- **"Works across markets" ignored markets with no trades.** With three
  markets loaded and one silent, the gate asked for 2 of 2 instead of 2 of 3.
  A market that never traded now counts as one where the rule did not work,
  and appears in the per-market table with 0 trades.
- **Rows dropped at the daylight-saving change were not reported.** Timestamps
  that occur twice when the clocks go back (e.g. Europe/London, late October)
  were removed silently; the load report now counts them.
- **"Holds up on the latest data" could read `+nan R drift-free`** when the
  drift-free run was off or had no holdout trades.
- **Strategy parameters were not checked.** `long_only=flase` became False,
  `lookback=2.5` became 2, and values outside a parameter's range were
  accepted from the command line. All of these are now errors.
- **Several files of the same symbol on the command line** produced a
  cross-market gate for what is a single market.

### Faster

- **The coin-flip control is ~15x cheaper.** Each trade's result depends only
  on its own direction, so every trade is now resolved once long and once
  short, and each control draw picks per trade - two engine replays in total
  instead of one per draw. Identical numbers; a full run is about 3x faster and
  the test suite went from ~55 s to ~25 s. The dashboard now allows up to 2,000
  control draws for a steadier test.

### Added

- **Command line**
  - Each `--data` file gets the broker preset matching its symbol, as in the
    dashboard. `--preset` accepts a symbol or short name (`XAUUSD`, `gold`).
  - `--strict`: exit code 1 unless the verdict is PASS, for scripts and CI.
  - `--max-lot`, `--limit-valid`, `--seed` and `--no-probes`, which the
    dashboard had and the command line did not.
  - A warning when a run has no spread, commission or slippage at all.
  - Ambiguous `--strategy` names (`breakout`) are refused with the candidates
    listed, instead of silently taking the first match. An exact class or
    display name always wins.
  - Strategy and parameters are checked before the data loads, so a typo fails
    in a second rather than after a large M1 file is read.
  - Progress goes to stderr, and only on a terminal, so piped output is clean.
- **Dashboard**
  - Download buttons under the verdict: HTML report, `summary.json`, the gate
    table and the trades.
  - A notice when the sidebar has changed since the result on screen was
    produced.
  - The Data tab now describes the data behind the result on screen, not
    whatever is selected in the sidebar at the moment.
- **Report** (`edgeproof/report.py`, shared by both): the HTML report adds the
  account results, the entry-delay and by-year charts, the broker settings and
  any notes; `summary.json` adds the gate values, probe results, notes,
  holdout start, version and timestamp. Existing keys are unchanged.
