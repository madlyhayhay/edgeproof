"""The strategy interface.

A strategy is a pure function of price bars: it reads OHLC (plus an ``atr``
column the engine adds) and returns a table of signals. It never sees fills,
P&L or the future. Because it is pure, the validation suite can re-run it on a
drift-removed copy of the same market, which is the single most useful test
there is.

Each signal row is a decision taken at the CLOSE of bar ``bar``. The engine
fills it no earlier than the next bar - a strategy cannot trade the bar it
just looked at.

Signal columns
--------------
bar           int    index (0-based) of the bar whose close triggers the decision
direction     int    +1 long, -1 short
stop          float  stop distance in price units          } give one of these
stop_price    float  absolute stop level                   }
target        float  target distance in price units        } optional - leave NaN
target_price  float  absolute target level                 } to exit on time only
order         str    "market" (default) or "limit"
price         float  limit price, for order == "limit"
valid         int    bars a limit order stays live (default 12)
hold          int    max bars to hold after the fill (default: the run setting)
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = ["bar", "direction", "stop", "stop_price", "target", "target_price",
                  "order", "price", "valid", "hold"]


@dataclass(frozen=True)
class Param:
    """One tunable input. The dashboard builds its widgets from these."""

    name: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple | None = None
    help: str = ""


class Strategy:
    """Subclass this. Set ``name``, ``description``, ``params``; implement ``generate``."""

    name: str = "Strategy"
    description: str = ""
    params: tuple[Param, ...] = ()
    #: Timeframe the dashboard pre-selects.
    timeframe: str = "H1"

    def __init__(self, **values: Any) -> None:
        merged = {p.name: p.default for p in self.params}
        unknown = set(values) - set(merged)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                             f"expected {sorted(merged)}")
        merged.update(values)
        for p in self.params:
            merged[p.name] = _coerce(self.name, p, merged[p.name])
        self.values = merged
        self.p = SimpleNamespace(**merged)

    def generate(self, bars: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.values.items())
        return f"{type(self).__name__}({args})"


_TRUE = ("1", "true", "yes", "on", "y", "t")
_FALSE = ("0", "false", "no", "off", "n", "f")


def _coerce(owner: str, p: Param, v: Any) -> Any:
    """Convert a value (often a string from the command line) to the parameter's
    type and check it against the parameter's choices and range. A typo such as
    ``long_only=flase`` used to become False silently; now it is an error."""
    def bad(msg: str) -> ValueError:
        return ValueError(f"{owner}: {p.name} {msg}, got {v!r}")

    if isinstance(p.default, bool):
        if isinstance(v, (bool, np.bool_)):
            v = bool(v)
        else:
            s = str(v).strip().lower()
            if s not in _TRUE + _FALSE:
                raise bad("must be true or false")
            v = s in _TRUE
    elif isinstance(p.default, int):
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise bad("must be a whole number") from None
        if not np.isfinite(f) or f != int(f):
            raise bad("must be a whole number")
        v = int(f)
    elif isinstance(p.default, float):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise bad("must be a number") from None
        if not np.isfinite(v):
            raise bad("must be a finite number")
    if p.choices is not None:
        if v not in p.choices:
            raise bad(f"must be one of {p.choices}")
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        if p.min is not None and v < p.min:
            raise bad(f"must be at least {p.min:g}")
        if p.max is not None and v > p.max:
            raise bad(f"must be at most {p.max:g}")
    return v


# ---------------------------------------------------------------- helpers
def empty_signals() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object" if c == "order" else "float")
                         for c in SIGNAL_COLUMNS})


def market_signals(bars: pd.DataFrame, direction: np.ndarray, stop_atr: float,
                   target_r: float, hold: int | None = None) -> pd.DataFrame:
    """Signals for a plain market-order strategy with an ATR stop and an R target.

    ``direction`` is an array aligned with ``bars``: +1, -1 or 0 on each bar.
    ``target_r`` <= 0 means no target (exit on stop or time only).
    """
    direction = np.asarray(direction, dtype=float)
    atr = bars["atr"].to_numpy(float)
    ok = np.flatnonzero((direction != 0) & np.isfinite(direction) & np.isfinite(atr) & (atr > 0))
    if not len(ok):
        return empty_signals()
    stop = stop_atr * atr[ok]
    out = pd.DataFrame({
        "bar": ok,
        "direction": np.sign(direction[ok]).astype(int),
        "stop": stop,
        "target": stop * target_r if target_r > 0 else np.nan,
        "order": "market",
    })
    if hold is not None:
        out["hold"] = int(hold)
    return out


def crosses(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """+1 where ``a`` crosses above ``b`` on this bar, -1 where it crosses below."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    above = a > b
    prev = np.r_[np.nan, (a - b)[:-1]]
    up = above & (prev <= 0)
    dn = (~above) & (a < b) & (prev >= 0)
    return np.where(up, 1, np.where(dn, -1, 0))
