"""Broker export formats and the timezone handling."""

import pandas as pd
import pytest

from edgeproof.data import load_prices, resample, to_utc


def load(tmp_path, name, text, tz="UTC"):
    p = tmp_path / name
    p.write_text(text)
    return load_prices(p, source_tz=tz)


def test_mt5_export_in_broker_time(tmp_path):
    text = ("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
            "2024.01.02\t00:00:00\t2063.10\t2064.00\t2062.50\t2063.80\t120\t0\t20\n"
            "2024.01.02\t00:01:00\t2063.80\t2064.20\t2063.40\t2064.00\t98\t0\t20\n")
    d = load(tmp_path, "XAUUSD_M1.csv", text, tz="NY+7")
    # 00:00 server = 17:00 New York (EST) = 22:00 UTC the day before
    assert d.bars.index[0] == pd.Timestamp("2024-01-01 22:00", tz="UTC")
    assert d.symbol == "XAUUSD"
    assert "spread" in d.bars


@pytest.mark.parametrize("close, spread, expect, unit", [
    ("2063.10", "20", 0.20, "points of 0.01"),           # gold: 20 points = 20 cents
    ("1.10010", "8", 0.00008, "points of 1e-05"),        # EURUSD: 8 points = 0.8 pips
    ("2063.10", "0.25", 0.25, "price units"),            # already a price: left alone
])
def test_spread_column_is_converted_to_price_units(tmp_path, close, spread, expect, unit):
    text = ("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
            f"2024.01.02\t00:00:00\t{close}\t{close}\t{close}\t{close}\t1\t0\t{spread}\n"
            f"2024.01.02\t00:01:00\t{close}\t{close}\t{close}\t{close}\t1\t0\t{spread}\n")
    d = load(tmp_path, "X.csv", text)
    assert d.bars["spread"].iloc[0] == pytest.approx(expect)
    assert d.report.spread_unit == unit
    assert "spread column read as" in d.report.summary()


def test_ny_plus_7_follows_us_daylight_saving():
    summer = to_utc(pd.DatetimeIndex(["2024-07-02 00:00"]), "NY+7")
    assert summer[0] == pd.Timestamp("2024-07-01 21:00", tz="UTC")   # EDT: UTC-4


def test_mt4_export_without_header(tmp_path):
    d = load(tmp_path, "EURUSD.csv",
             "2024.01.02,00:00,1.10010,1.10050,1.09990,1.10020,85\n"
             "2024.01.02,00:01,1.10020,1.10060,1.10000,1.10040,70\n")
    assert len(d.bars) == 2
    assert d.bars["close"].iloc[1] == pytest.approx(1.1004)


def test_tradingview_unix_seconds(tmp_path):
    d = load(tmp_path, "BTC.csv", "time,open,high,low,close,Volume\n"
             "1704153600,42000,42100,41900,42050,10\n1704153660,42050,42080,42000,42010,8\n")
    assert d.bars.index[0] == pd.Timestamp("2024-01-02 00:00", tz="UTC")


def test_dukascopy_day_first(tmp_path):
    d = load(tmp_path, "GBPUSD.csv", "Gmt time,Open,High,Low,Close,Volume\n"
             "02.01.2024 00:00:00.000,1.27,1.28,1.26,1.275,1\n"
             "02.01.2024 00:01:00.000,1.275,1.28,1.27,1.276,1\n")
    assert d.bars.index[0] == pd.Timestamp("2024-01-02", tz="UTC")


def test_histdata_semicolon_no_header(tmp_path):
    d = load(tmp_path, "USDJPY.csv", "20240102 000000;141.0;141.2;140.9;141.1;0\n"
                                      "20240102 000100;141.1;141.3;141.0;141.2;0\n")
    assert d.bars.index[1] == pd.Timestamp("2024-01-02 00:01", tz="UTC")


def test_fixed_offset():
    t = to_utc(pd.DatetimeIndex(["2024-01-02 02:00"]), "UTC+2")
    assert t[0] == pd.Timestamp("2024-01-02 00:00", tz="UTC")


def test_rows_lost_to_the_clocks_going_back_are_reported(tmp_path):
    # London, 27 Oct 2024: 01:00-01:59 happens twice, so 01:30 has no single UTC time
    rows = "\n".join(["2024-10-27 00:30,1,1,1,1", "2024-10-27 01:30,1,1,1,1",
                      "2024-10-27 02:30,1,1,1,1"])
    d = load(tmp_path, "X.csv", "time,open,high,low,close\n" + rows, tz="Europe/London")
    assert len(d.bars) == 2
    assert d.report.dst_ambiguous_removed == 1
    assert "daylight saving" in d.report.summary()


def test_duplicates_are_removed_and_reported(tmp_path):
    rows = "\n".join(["2024-01-02 00:00,1,1,1,1", "2024-01-02 00:00,1,1,1,1",
                      "2024-01-02 00:01,1,1,1,1"])
    d = load(tmp_path, "X.csv", "time,open,high,low,close\n" + rows)
    assert len(d.bars) == 2 and d.report.duplicates_removed == 1


def test_bad_bars_are_repaired(tmp_path):
    d = load(tmp_path, "X.csv", "time,open,high,low,close\n2024-01-02 00:00,10,9,11,10\n"
                                "2024-01-02 00:01,10,10,10,10\n")
    b = d.bars.iloc[0]
    assert b["high"] == 11 and b["low"] == 9 and d.report.bars_repaired == 1


def test_index_is_nanoseconds(tmp_path):
    d = load(tmp_path, "X.csv", "time,open,high,low,close\n2024-01-02 00:00,1,1,1,1\n"
                                "2024-01-02 00:01,1,1,1,1\n")
    assert d.bars.index.unit == "ns"


def test_missing_columns_explain_themselves(tmp_path):
    with pytest.raises(ValueError, match="open/high/low/close"):
        load(tmp_path, "X.csv", "time,price_a,price_b\n2024-01-02,1,2\n")


def test_uploaded_bytes_load_like_a_file():
    # the dashboard's upload widget passes bytes, not a path
    raw = b"time,open,high,low,close\n2024-01-02 00:00,1,2,0.5,1.5\n2024-01-02 00:01,1.5,2,1,1.8\n"
    d = load_prices("SPX500_upload.csv", source_tz="UTC", raw=raw)
    assert d.symbol == "SPX500" and len(d.bars) == 2


def test_resample_labels_bars_by_their_open(bars_factory):
    b = bars_factory([(1, 2, 0.5, 1.5)] * 120)
    h = resample(b, "H1")
    assert list(h.index) == [pd.Timestamp("2024-01-02 00:00", tz="UTC"),
                             pd.Timestamp("2024-01-02 01:00", tz="UTC")]
