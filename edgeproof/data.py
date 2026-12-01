"""Load OHLC price history from whatever your broker or data vendor exported.

Supported without any configuration:

    MetaTrader 5 export     <DATE>  <TIME>  <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>
    MetaTrader 4 export     2024.01.02,00:00,1.1000,1.1010,1.0990,1.1005,123      (no header)
    TradingView export      time,open,high,low,close,Volume        (unix seconds or ISO)
    Dukascopy               Gmt time,Open,High,Low,Close,Volume    (01.01.2024 00:00:00.000)
    HistData                20240102 000000;1.1;1.2;1.0;1.1;0      (no header, semicolon)
    Binance klines          open_time (ms), open, high, low, close, volume, ...
    any CSV / parquet       with a time column and open/high/low/close in any case

Everything is converted to a UTC DatetimeIndex. Timestamps in broker exports are
almost never UTC: most MT4/MT5 brokers run their server clock at New York + 7
hours, so the trading day rolls at midnight server time all year. Getting this
wrong shifts every time-of-day rule by one to three hours and silently changes
the answer, which is why the source timezone is a required, visible choice.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

OHLC = ("open", "high", "low", "close")

#: Accepted spellings, matched after lower-casing and stripping <>, spaces, _ and -.
_ALIASES = {
    "time": ("time", "datetime", "timestamp", "gmttime", "localtime", "opentime",
             "date_time", "dateandtime", "ts", "candletime"),
    "date": ("date", "day"),
    "open": ("open", "o", "openprice", "bidopen"),
    "high": ("high", "h", "highprice", "bidhigh", "max"),
    "low": ("low", "l", "lowprice", "bidlow", "min"),
    "close": ("close", "c", "closeprice", "bidclose", "last", "price"),
    "volume": ("volume", "vol", "tickvol", "tickvolume", "realvolume", "v"),
    "spread": ("spread",),
}

#: Labels for the timezone picker -> resolver keyword.
TIMEZONES = {
    "UTC": "UTC",
    "Broker server time (New York + 7h, most MT4/MT5 brokers)": "NY+7",
    "UTC+2 (fixed, no daylight saving)": "UTC+2",
    "UTC+3 (fixed, no daylight saving)": "UTC+3",
    "America/New_York": "America/New_York",
    "Europe/London": "Europe/London",
    "Europe/Berlin": "Europe/Berlin",
    "Asia/Tokyo": "Asia/Tokyo",
    "Australia/Sydney": "Australia/Sydney",
}

_DT_FORMATS = (
    "%Y.%m.%d %H:%M:%S", "%Y.%m.%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%d.%m.%Y %H:%M:%S.%f",
    "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%Y%m%d %H%M%S", "%Y%m%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
    "%Y.%m.%d", "%Y-%m-%d", "%Y%m%d", "%d.%m.%Y", "%m/%d/%Y",
)


@dataclass
class LoadReport:
    """What the loader found and what it changed. Shown on the dashboard."""

    source: str = ""
    detected_format: str = ""
    rows_read: int = 0
    rows_kept: int = 0
    duplicates_removed: int = 0
    bad_rows_removed: int = 0
    #: Rows whose local timestamp happened twice (clocks going back for daylight
    #: saving), so the UTC time cannot be known.
    dst_ambiguous_removed: int = 0
    bars_repaired: int = 0
    timezone: str = "UTC"
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    timeframe: str = "?"
    timeframe_minutes: float = float("nan")
    largest_gaps: list[tuple[pd.Timestamp, pd.Timedelta]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: How the file's spread column was read ("" when it has none), and its size
    #: in price units after conversion.
    spread_unit: str = ""
    spread_median: float = float("nan")
    spread_p99: float = float("nan")

    def summary(self) -> str:
        lines = [
            f"{self.source}: {self.rows_kept:,} bars, {self.timeframe} "
            f"({self.start:%Y-%m-%d %H:%M} -> {self.end:%Y-%m-%d %H:%M} UTC)"
            if self.start is not None else f"{self.source}: no bars",
            f"  format: {self.detected_format}; source timezone: {self.timezone}",
        ]
        if self.duplicates_removed:
            lines.append(f"  removed {self.duplicates_removed:,} duplicate timestamps")
        if self.bad_rows_removed:
            lines.append(f"  removed {self.bad_rows_removed:,} rows with missing or non-positive prices")
        if self.dst_ambiguous_removed:
            lines.append(f"  removed {self.dst_ambiguous_removed:,} rows whose local time occurs twice "
                         "when the clocks go back (daylight saving)")
        if self.bars_repaired:
            lines.append(f"  repaired {self.bars_repaired:,} bars whose high/low did not contain open/close")
        if self.spread_unit:
            lines.append(f"  spread column read as {self.spread_unit}: median {self.spread_median:.6g}, "
                         f"1% of bars wider than {self.spread_p99:.6g} (price units)")
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass
class PriceData:
    """A loaded instrument: UTC-indexed OHLC bars plus the load report."""

    symbol: str
    bars: pd.DataFrame
    report: LoadReport

    @property
    def timeframe_minutes(self) -> float:
        return self.report.timeframe_minutes


def as_ns(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Nanosecond resolution, always. pandas 2 defaults to ns and pandas 3 to us;
    anything that reads ``.asi8`` (the engine does) must not depend on which one
    the user happens to have installed."""
    return pd.DatetimeIndex(index).as_unit("ns")


# ---------------------------------------------------------------- reading
def _norm(name: str) -> str:
    return re.sub(r"[<>\s_\-./]", "", str(name).strip().lower())


def _sniff(text: str) -> tuple[str, bool]:
    """Delimiter and whether the first line is a header."""
    sample = text[:8192]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", ";", "\t", "|")}
        delim = max(counts, key=counts.get)
        if counts[delim] == 0:
            delim = r"\s+"
    first = sample.splitlines()[0] if sample.splitlines() else ""
    fields = re.split(delim if delim != r"\s+" else r"\s+", first.strip())
    numeric = 0
    for f in fields:
        try:
            float(f.replace(":", "").replace(".", "", 1).replace("-", "").replace("/", ""))
            numeric += 1
        except ValueError:
            pass
    has_header = numeric < max(1, len(fields) // 2)
    return delim, has_header


def _read_table(path: Path, raw: bytes | None) -> tuple[pd.DataFrame, str]:
    name = path.name.lower()
    if name.endswith((".parquet", ".pq")):
        df = pd.read_parquet(io.BytesIO(raw) if raw is not None else path)
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index(names="time")
        return df, "parquet"
    if raw is None:
        raw = path.read_bytes()
    if name.endswith(".gz"):
        import gzip
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8-sig", errors="replace")
    delim, has_header = _sniff(text)
    df = pd.read_csv(io.StringIO(text), sep=delim, header=0 if has_header else None,
                     engine="python" if delim == r"\s+" else "c", dtype=str)
    if not has_header:
        df = _name_headerless(df)
        kind = "headerless CSV"
    else:
        kind = "CSV"
    label = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(delim, "whitespace")
    return df, f"{kind}, {label}-separated"


def _name_headerless(df: pd.DataFrame) -> pd.DataFrame:
    """MT4 / HistData style files with no header row."""
    ncol = df.shape[1]

    def looks_numeric(series: pd.Series) -> bool:
        return pd.to_numeric(series.head(50), errors="coerce").notna().mean() > 0.9

    first_is_price = looks_numeric(df.iloc[:, 0])
    second_is_price = ncol > 1 and looks_numeric(df.iloc[:, 1])
    if not first_is_price and not second_is_price and ncol >= 6:
        names = ["date", "time", "open", "high", "low", "close", "volume"]
    elif first_is_price and ncol >= 5 and df.iloc[:, 0].astype(str).str.len().median() >= 10:
        names = ["time", "open", "high", "low", "close", "volume"]      # epoch first
    else:
        names = ["time", "open", "high", "low", "close", "volume"]
    names = (names + [f"extra{i}" for i in range(ncol)])[:ncol]
    df.columns = names
    return df


def _map_columns(df: pd.DataFrame) -> dict[str, str]:
    found: dict[str, str] = {}
    norm = {_norm(c): c for c in df.columns}
    for key, aliases in _ALIASES.items():
        for a in aliases:
            if _norm(a) in norm:
                found[key] = norm[_norm(a)]
                break
    return found


def _parse_times(values: pd.Series) -> pd.DatetimeIndex:
    s = values.astype(str).str.strip()
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().mean() > 0.99 and s.str.len().median() >= 9:
        med = float(numeric.median())
        unit = "ns" if med > 1e17 else "us" if med > 1e14 else "ms" if med > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(numeric, unit=unit, errors="coerce"))
    sample = s.head(200)
    for fmt in _DT_FORMATS:
        ok = pd.to_datetime(sample, format=fmt, errors="coerce").notna().mean()
        if ok > 0.98:
            return pd.DatetimeIndex(pd.to_datetime(s, format=fmt, errors="coerce"))
    dayfirst = bool(re.match(r"^\d{2}[./]\d{2}[./]\d{4}", s.iloc[0])) if len(s) else False
    return pd.DatetimeIndex(pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed"))


# ---------------------------------------------------------------- timezone
def to_utc(index: pd.DatetimeIndex, source_tz: str) -> pd.DatetimeIndex:
    """Convert timestamps recorded in ``source_tz`` to UTC.

    ``source_tz`` may be an IANA name, "UTC+N"/"UTC-N" for a fixed offset, or
    "NY+7" for broker servers whose clock is New York wall time plus seven hours.
    Already tz-aware timestamps are simply converted.
    """
    if index.tz is not None:
        return index.tz_convert("UTC")
    tz = source_tz.strip()
    if tz.upper() in ("UTC", "GMT", "Z"):
        return index.tz_localize("UTC")
    m = re.fullmatch(r"(?:UTC|GMT)\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?", tz, re.I)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        off = pd.Timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0))
        return (index - sign * off).tz_localize("UTC")
    if tz.upper().replace(" ", "") in ("NY+7", "AMERICA/NEW_YORK+7", "BROKER"):
        ny = (index - pd.Timedelta(hours=7)).tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="shift_forward")
        return ny.tz_convert("UTC")
    return index.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")


# ---------------------------------------------------------------- public API
def load_prices(path: str | Path, source_tz: str = "UTC", symbol: str | None = None,
                raw: bytes | None = None) -> PriceData:
    """Read a price file, normalise it and return UTC bars plus a report.

    ``raw`` lets a caller (the dashboard's upload widget) pass bytes directly;
    ``path`` is then only used for its file name.
    """
    path = Path(path)
    rep = LoadReport(source=path.name, timezone=source_tz)
    df, kind = _read_table(path, raw)
    rep.rows_read = len(df)
    cols = _map_columns(df)

    missing = [c for c in OHLC if c not in cols]
    if missing:
        raise ValueError(
            f"{path.name}: could not find column(s) {missing}. Columns present: "
            f"{list(df.columns)[:12]}. Rename them to open/high/low/close and time.")

    if "date" in cols and "time" in cols and cols["date"] != cols["time"]:
        stamp = df[cols["date"]].astype(str).str.strip() + " " + df[cols["time"]].astype(str).str.strip()
        kind += "; separate date and time columns"
    elif "time" in cols:
        stamp = df[cols["time"]]
    elif "date" in cols:
        stamp = df[cols["date"]]
    else:
        raise ValueError(f"{path.name}: no time or date column found in {list(df.columns)[:12]}")

    idx = _parse_times(stamp)
    out = pd.DataFrame({k: pd.to_numeric(df[cols[k]], errors="coerce").to_numpy(float)
                        for k in OHLC}, index=idx)
    if "volume" in cols:
        out["volume"] = pd.to_numeric(df[cols["volume"]], errors="coerce").to_numpy(float)
    if "spread" in cols:
        out["spread"], rep.spread_unit = _spread_in_price_units(df[cols["spread"]],
                                                                df[cols["close"]])
    rep.detected_format = kind

    bad = out.index.isna() | out[list(OHLC)].isna().any(axis=1).to_numpy() \
        | (out[list(OHLC)] <= 0).any(axis=1).to_numpy()
    rep.bad_rows_removed = int(bad.sum())
    out = out[~bad]

    out.index = as_ns(to_utc(pd.DatetimeIndex(out.index), source_tz))
    ambiguous = out.index.isna()
    rep.dst_ambiguous_removed = int(ambiguous.sum())
    out = out[~ambiguous]
    out = out.sort_index()
    dup = out.index.duplicated(keep="first")
    rep.duplicates_removed = int(dup.sum())
    out = out[~dup]

    hi = out[["open", "high", "low", "close"]].max(axis=1)
    lo = out[["open", "high", "low", "close"]].min(axis=1)
    fix = (out["high"] < hi) | (out["low"] > lo)
    rep.bars_repaired = int(fix.sum())
    out["high"], out["low"] = hi, lo
    out.index.name = "time"

    rep.rows_kept = len(out)
    if len(out):
        rep.start, rep.end = out.index[0], out.index[-1]
        _describe_spacing(out.index, rep)
    if "spread" in out and out["spread"].notna().any():
        rep.spread_median = float(out["spread"].median())
        rep.spread_p99 = float(out["spread"].quantile(0.99))
    elif "spread" in out:
        out = out.drop(columns="spread")
        rep.spread_unit = ""
    if rep.duplicates_removed > 0.001 * max(rep.rows_read, 1):
        rep.warnings.append(
            f"{rep.duplicates_removed:,} duplicate timestamps "
            f"({rep.duplicates_removed / max(rep.rows_read, 1):.1%} of rows) - check the export; "
            "the first of each was kept")
    if rep.bars_repaired > 0.001 * max(rep.rows_kept, 1):
        rep.warnings.append(f"{rep.bars_repaired:,} bars had a high/low that did not contain the open/close")
    name = symbol or re.split(r"[_\-. ]", path.stem)[0].upper()
    return PriceData(symbol=name, bars=out, report=rep)


def _spread_in_price_units(spread: pd.Series, close: pd.Series) -> tuple[np.ndarray, str]:
    """A spread column converted to price units, and how it was read.

    MetaTrader records spread in whole POINTS - the smallest price step, 0.01 on
    a two-decimal gold quote, 0.00001 on a five-decimal EURUSD quote - so whole
    numbers are read as points, with the point taken from the prices' decimals.
    Anything with a fractional part is taken to be in price units already.
    """
    s = pd.to_numeric(spread, errors="coerce")
    vals = s.dropna()
    if not len(vals) or not np.allclose(vals, vals.round()):
        return s.to_numpy(float), "price units"
    text = close.astype(str).str.strip().head(5000)
    decimals = text.str.extract(r"\.(\d+)$")[0].str.len().dropna()
    decimals = decimals[decimals <= 8]          # 1.1000000000000001 is float noise, not a quote
    places = int(decimals.max()) if len(decimals) else 0
    point = 10.0 ** -places
    return (s * point).to_numpy(float), f"points of {point:g}"


def _describe_spacing(index: pd.DatetimeIndex, rep: LoadReport) -> None:
    d = np.diff(as_ns(index).asi8) / 6e10   # minutes
    if not len(d):
        return
    med = float(np.median(d))
    rep.timeframe_minutes = med
    rep.timeframe = timeframe_label(med)
    gaps = pd.Series(d, index=index[1:])
    big = gaps[gaps > max(med * 10, 60 * 72)].nlargest(5)
    rep.largest_gaps = [(t, pd.Timedelta(minutes=float(m))) for t, m in big.items()]
    if len(big):
        rep.warnings.append(
            f"{int((gaps > max(med * 10, 60 * 72)).sum())} gap(s) longer than 3 days "
            f"(longest {pd.Timedelta(minutes=float(big.iloc[0]))} from {big.index[0]:%Y-%m-%d})")


def timeframe_label(minutes: float) -> str:
    table = [(1, "M1"), (5, "M5"), (15, "M15"), (30, "M30"), (60, "H1"),
             (240, "H4"), (1440, "D1"), (10080, "W1")]
    for m, lab in table:
        if abs(minutes - m) <= m * 0.1:
            return lab
    return f"{minutes:g} min"


#: Strategy timeframes offered by the dashboard and CLI.
TIMEFRAMES = {"M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
              "H1": "1h", "H4": "4h", "D1": "1D"}
_TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


def tf_minutes(label: str) -> int:
    return _TF_MINUTES[label]


def resample(bars: pd.DataFrame, label: str) -> pd.DataFrame:
    """Aggregate to a coarser timeframe. Bars are labelled by their OPEN time."""
    rule = TIMEFRAMES.get(label, label)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in bars:
        agg["volume"] = "sum"
    out = bars.resample(rule, label="left", closed="left").agg(agg)
    out = out.dropna(subset=["open"])
    out.index = as_ns(out.index)
    return out


def add_atr(bars: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder ATR, known at each bar's close (it includes that bar)."""
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(),
                    (bars["low"] - prev).abs()], axis=1).max(axis=1)
    out = bars.copy()
    out["atr"] = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return out


def clock_check(bars: pd.DataFrame, break_hour_ny: int = 17) -> pd.DataFrame:
    """Where does each month's quietest New York hour fall?

    Gold, US index futures and spot FX all pause or thin out at 17:00 New York
    every weekday. With a correct clock the emptiest hour sits there every month;
    any other hour is the size and sign of a timezone error. Only meaningful for
    intraday data on those markets.
    """
    if len(bars) < 1000:
        return pd.DataFrame()
    ny = bars.index.tz_convert("America/New_York")
    wk = ny.day_of_week < 5
    frame = pd.DataFrame({"month": ny[wk].strftime("%Y-%m"), "hour": ny[wk].hour})
    tab = frame.groupby(["month", "hour"]).size().unstack(fill_value=0).reindex(
        columns=range(24), fill_value=0)
    tab = tab[tab.sum(axis=1) > 200]
    if tab.empty:
        return pd.DataFrame()
    quiet = tab.to_numpy().argmin(axis=1)
    return pd.DataFrame({"quietest_ny_hour": quiet,
                         "offset_hours": [((q - break_hour_ny + 12) % 24) - 12 for q in quiet]},
                        index=tab.index)
