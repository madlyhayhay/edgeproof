"""The fill rules, one hand-built price path each. Every number here can be
worked out on paper; if one of these fails, the engine is lying."""

import numpy as np
import pandas as pd
import pytest

from edgeproof import engine
from edgeproof.engine import EngineConfig
from edgeproof.market import MarketSpec

FLAT = (101.0, 101.0, 101.0, 101.0)


def run(bars, signals, market=None, **cfg):
    sig = bars.copy()
    sig["atr"] = 1.0
    return engine.run(sig, bars, pd.DataFrame(signals), market or MarketSpec(),
                      EngineConfig(**cfg))


def test_fills_at_next_bar_open_not_signal_close(bars_factory):
    bars = bars_factory([(100, 100, 100, 100), (101, 101.2, 100.8, 101)] + [FLAT] * 5)
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [5.0], "target": [10.0]})
    assert tr["entry"].iloc[0] == pytest.approx(101.0)     # not the signal close of 100
    assert tr["entry_time"].iloc[0] == bars.index[1]


@pytest.mark.parametrize("direction, entry", [(1, 101.5), (-1, 101.0)])
def test_longs_buy_the_ask_shorts_sell_the_bid(bars_factory, direction, entry):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6)
    tr = run(bars, {"bar": [0], "direction": [direction], "stop": [5.0], "target": [10.0]},
             MarketSpec(spread=0.5))
    assert tr["entry"].iloc[0] == pytest.approx(entry)


def test_short_stop_is_hit_by_the_ask(bars_factory):
    # short at bid 101, stop 1.0 -> 102. Bid high 101.6 never reaches it,
    # but the ask (bid + 0.5) does.
    bars = bars_factory([(100, 100, 100, 100), FLAT, (101, 101.6, 100.9, 101)] + [FLAT] * 4)
    tr = run(bars, {"bar": [0], "direction": [-1], "stop": [1.0], "target": [5.0]},
             MarketSpec(spread=0.5))
    assert tr["exit_reason"].iloc[0] == "stop"


def test_stop_and_target_in_one_bar_counts_as_the_stop(bars_factory):
    bars = bars_factory([(100, 100, 100, 100), FLAT, (101, 103.5, 99.5, 101)] + [FLAT] * 3)
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [1.0], "target": [2.0]})
    assert tr["exit_reason"].iloc[0] == "stop"
    assert bool(tr["ambiguous"].iloc[0])
    assert tr["r"].iloc[0] == pytest.approx(-1.0)


def test_gap_through_the_stop_fills_at_the_open(bars_factory):
    bars = bars_factory([(100, 100, 100, 100), FLAT, (97, 97.5, 96.5, 97)] + [FLAT] * 3)
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [1.0], "target": [5.0]})
    assert tr["exit"].iloc[0] == pytest.approx(97.0)       # worse than the 100 stop
    assert tr["r"].iloc[0] == pytest.approx(-4.0)


@pytest.mark.parametrize("mode, filled", [("touch", True), ("penetrate", False)])
def test_limit_touch_versus_penetrate(bars_factory, mode, filled):
    # sell limit at 105; the high reaches exactly 105 and no further
    bars = bars_factory([(100, 100, 100, 100), (103, 104, 102.5, 103.5),
                         (104, 105.0, 103.5, 104), (104, 104.5, 103.5, 104)] + [FLAT] * 5)
    sig = {"bar": [0], "direction": [-1], "stop": [1.0], "target": [2.0],
           "order": ["limit"], "price": [105.0], "valid": [5]}
    tr = run(bars, sig, limit_fill=mode)
    assert (len(tr) == 1) == filled
    if filled:
        assert tr["entry"].iloc[0] == pytest.approx(105.0)


def test_target_on_the_limit_fill_bar_is_not_counted(bars_factory):
    # fill at 105 on bar 2, whose low also reaches the 103 target. Whether the
    # low came before or after the fill is unknowable, so it must not count.
    bars = bars_factory([(100, 100, 100, 100), (104, 104.5, 103.8, 104),
                         (104.5, 105.0, 102.5, 104), (104, 104.2, 103.8, 104),
                         (104, 104.1, 102.9, 103.5)] + [(103.5,) * 4] * 4)
    sig = {"bar": [0], "direction": [-1], "stop": [1.0], "target": [2.0],
           "order": ["limit"], "price": [105.0], "valid": [5]}
    tr = run(bars, sig)
    assert tr["exit_reason"].iloc[0] == "target"
    assert tr["exit_time"].iloc[0] == bars.index[5]        # bar 4 closes at index[5]


def test_one_position_at_a_time(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 10)
    tr = run(bars, {"bar": [0, 1], "direction": [1, 1], "stop": [5.0, 5.0],
                    "target": [10.0, 10.0]}, max_hold=5)
    assert len(tr) == 1


def test_time_exit_counts_strategy_bars(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 8)
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [5.0], "target": [10.0]}, max_hold=3)
    assert tr["exit_reason"].iloc[0] == "time"
    assert tr["exit_time"].iloc[0] == bars.index[4]


def test_commission_is_charged_in_r(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6)
    m = MarketSpec(commission_per_lot=7.0, contract_size=100)    # 0.07 price units
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [1.0], "target": [5.0]}, m, max_hold=3)
    assert tr["r"].iloc[0] == pytest.approx(-0.07)


def test_control_replay_mirrors_the_bracket(bars_factory):
    # a short with an ABSOLUTE target below the entry. Flipped to a long, a
    # control that kept the absolute target would find it behind the entry
    # and drop the trade. It must mirror the distance instead.
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 8)
    sig = {"bar": [0], "direction": [-1], "stop": [1.0], "target_price": [99.0]}
    tr = run(bars, sig, max_hold=4)
    flipped = engine.replay(bars, tr, np.array([1]), MarketSpec(), EngineConfig(max_hold=4))
    assert np.isfinite(flipped).all()


def test_microsecond_timestamps_from_pandas_3(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6, unit="us")
    tr = run(bars, {"bar": [0], "direction": [1], "stop": [5.0], "target": [10.0]})
    assert tr["entry_time"].iloc[0].year == 2024


@pytest.mark.parametrize("entry, exit, nights", [
    ("2024-01-02 20:00", "2024-01-04 23:00", 5),   # Tue 22:00, Wed 22:00 (x3), Thu 22:00
    ("2024-01-05 20:00", "2024-01-08 23:00", 2),   # Fri 22:00, Mon 22:00 - no weekend charge
    ("2024-01-02 22:30", "2024-01-03 21:00", 0),   # inside one trading day
])
def test_swap_nights(entry, exit, nights):
    ns = lambda s: pd.Timestamp(s, tz="UTC").value  # noqa: E731
    assert engine._nights(ns(entry), ns(exit), 22) == nights


def run_spread(bars, signals, spread, market=None, **cfg):
    sig = bars.copy()
    sig["atr"] = 1.0
    return engine.run(sig, bars, pd.DataFrame(signals), market or MarketSpec(),
                      EngineConfig(**cfg), spread=np.asarray(spread, float))


def test_bar_spread_long_pays_the_ask_of_its_fill_bar(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6)
    spread = [0.1, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1]               # wide on the fill bar only
    tr = run_spread(bars, {"bar": [0], "direction": [1], "stop": [5.0], "target": [10.0]}, spread)
    assert tr["entry"].iloc[0] == pytest.approx(101.5)          # not 101.1


def test_bar_spread_short_is_stopped_by_a_widened_ask(bars_factory):
    # short at bid 101, stop 102. Bar 3's bid high is 101.6: a 0.1 spread puts
    # the ask at 101.7 (safe), the 0.5 it actually had puts it at 102.1 (stopped).
    rows = [(100, 100, 100, 100), FLAT, FLAT, (101, 101.6, 100.9, 101)] + [FLAT] * 4
    sig = {"bar": [0], "direction": [-1], "stop": [1.0], "target": [5.0]}
    steady = run(bars_factory(rows), sig, MarketSpec(spread=0.1), max_hold=6)
    wide = run_spread(bars_factory(rows), sig, [0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1, 0.1],
                      max_hold=6)
    assert steady["exit_reason"].iloc[0] == "time"
    assert wide["exit_reason"].iloc[0] == "stop"
    assert wide["r"].iloc[0] == pytest.approx(-1.0)


def test_bar_spread_short_pays_the_spread_of_its_exit_bar(bars_factory):
    # flat at 101: sold at the bid 101, bought back at the ask of the exit bar
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6)
    spread = [0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1]
    tr = run_spread(bars, {"bar": [0], "direction": [-1], "stop": [1.0], "target": [5.0]},
                    spread, max_hold=3)                         # exits at bar 3's close
    assert tr["exit"].iloc[0] == pytest.approx(101.5)
    assert tr["r"].iloc[0] == pytest.approx(-0.5)
    assert tr["cost_r"].iloc[0] == pytest.approx(0.5)


@pytest.mark.parametrize("price_is", ["bid", "mid"])
def test_a_constant_bar_spread_matches_the_constant_spread(bars_factory, price_is):
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 0.3, 400))
    rows = [(c, c + abs(e), c - abs(f), c) for c, e, f in zip(close, rng.normal(0, .2, 400),
                                                              rng.normal(0, .2, 400))]
    bars = bars_factory(rows)
    sig = {"bar": list(range(0, 380, 20)), "direction": [1 if k % 2 else -1 for k in range(19)],
           "stop": [1.0] * 19, "target": [1.5] * 19}
    m = MarketSpec(spread=0.3, slippage=0.01, price_is=price_is)
    a = run(bars, sig, m, max_hold=15)
    b = run_spread(bars, sig, np.full(len(bars), 0.3), m, max_hold=15)
    assert len(a) > 5
    pd.testing.assert_frame_equal(a, b)


def test_no_signals_gives_the_same_columns_as_a_run_that_traded(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] + [FLAT] * 6)
    none = run(bars, {"bar": [], "direction": []})
    some = run(bars, {"bar": [0], "direction": [1], "stop": [5.0], "target": [10.0]})
    assert len(none) == 0 and list(none.columns) == list(some.columns)
    assert "symbol" not in none.columns                  # the caller inserts it


def test_signal_on_the_last_bar_is_not_traded(bars_factory):
    bars = bars_factory([(100, 100, 100, 100)] * 3)
    tr = run(bars, {"bar": [2], "direction": [1], "stop": [1.0], "target": [1.0]})
    assert len(tr) == 0
