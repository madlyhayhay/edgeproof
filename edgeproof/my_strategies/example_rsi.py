"""Your own strategy - start by copying this file.

Every .py file in this folder is loaded by the dashboard and by
`edgeproof run --strategy ...`. Any class in it that subclasses Strategy shows up
in the strategy list. Restart the dashboard after adding a new file.

THE ONE RULE: a signal on bar i may only use bars 0..i. Use .shift(1) when you
need "the previous N bars", and never .shift(-1). The validation run checks this
for you ("No peeking at future bars") by re-running your strategy on truncated
data, so you will find out if you get it wrong.

This example: buy when RSI dips below a threshold while price is above its
long-term average; sell the mirror image. A classic retail rule - run it on your
data and see what the gates make of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edgeproof import Param, Strategy, market_signals


class RsiPullback(Strategy):
    # Shown in the strategy list and the report.
    name = "RSI pullback with trend filter (example)"
    description = ("Buys oversold dips in an uptrend and sells overbought rallies in a "
                   "downtrend. An example of how to write your own strategy.")
    # Timeframe the dashboard pre-selects. M1, M5, M15, M30, H1, H4 or D1.
    timeframe = "H1"

    # Each Param becomes a control in the dashboard and a --param on the command line.
    params = (
        Param("rsi_length", 14, 2, 100, 1, help="RSI lookback, in bars."),
        Param("oversold", 30.0, 1.0, 50.0, 1.0, help="Buy below this RSI."),
        Param("trend_length", 200, 10, 1000, 10, help="Trend filter: EMA length, in bars."),
        Param("stop_atr", 2.0, 0.25, 10.0, 0.25, help="Stop distance in ATRs."),
        Param("target_r", 2.0, 0.0, 10.0, 0.25, help="Target in multiples of the stop. 0 = none."),
    )

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:
        # `bars` has open, high, low, close (and an `atr` column the engine adds),
        # indexed by each bar's OPEN time in UTC, on the timeframe you picked.
        # Parameters are available as self.p.<name>.
        close = bars["close"]

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / self.p.rsi_length, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / self.p.rsi_length, adjust=False).mean()
        rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
        trend = close.ewm(span=self.p.trend_length, adjust=False).mean()

        oversold = rsi < self.p.oversold
        overbought = rsi > 100 - self.p.oversold
        # only the first bar of each dip/rally, not every bar it stays there
        new_low = oversold & ~oversold.shift(1, fill_value=False)
        new_high = overbought & ~overbought.shift(1, fill_value=False)

        direction = np.where(new_low & (close > trend), 1,
                             np.where(new_high & (close < trend), -1, 0))
        direction[: self.p.trend_length] = 0          # let the averages warm up

        # market_signals turns a +1/-1/0 array into the signal table the engine
        # expects, with an ATR-based stop and an R-multiple target. For limit
        # orders or structural stops, build the table yourself - see the
        # Quasimodo strategy in edgeproof/strategies/builtin.py and the column
        # list in edgeproof/strategy.py.
        return market_signals(bars, direction, self.p.stop_atr, self.p.target_r)
