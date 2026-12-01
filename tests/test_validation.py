"""The gate battery, on markets where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from edgeproof import EngineConfig, MarketSpec, Param, Strategy, ValidationConfig, evaluate
from edgeproof.strategies.builtin import DonchianBreakout
from edgeproof.strategy import market_signals
from edgeproof.synthetic import make_demo
from edgeproof.validate import cap_top, detrend_yearly, lookahead_check

MARKET = MarketSpec("DEMO", spread=0.01, slippage=0.002, contract_size=100, leverage=30)
FAST = ValidationConfig(control_draws=10, bootstrap_reps=300)


def gates(v):
    return {g.key: g.passed for g in v.gates}


def test_random_walk_fails():
    v = evaluate([make_demo("random_walk", years=2, seed=3)], DonchianBreakout(), "M15",
                 MARKET, EngineConfig(), FAST)
    assert v.verdict == "FAIL"


def test_trend_rider_is_caught_by_the_drift_gate():
    """A long-only rule on a market that only goes up looks profitable and beats
    the coin-flip control. Only removing the drift exposes it."""
    v = evaluate([make_demo("trending", seed=2)], DonchianBreakout(long_only=True), "H1",
                 MARKET, EngineConfig(), FAST)
    g = gates(v)
    assert v.mean_r > 0
    assert g["control"] is True
    assert g["drift"] is False
    assert v.verdict == "FAIL"


def test_profit_from_the_bracket_alone_fails_the_coin_flip():
    """On a market where trends persist, random entries with a 2R target make
    money in either direction. The entry carries no information, so it must not
    pass - this got through when the control gate only compared averages."""
    from edgeproof.strategies.builtin import RandomEntry
    market = make_demo("momentum", seed=1)
    cfg = ValidationConfig(control_draws=30, bootstrap_reps=300, run_probes=False)
    runs = [evaluate([market], RandomEntry(seed=s), "H1", MARKET, EngineConfig(), cfg)
            for s in range(1, 9)]
    assert np.mean([v.mean_r for v in runs]) > 0            # the bracket does make money
    # A one-sided 95% test lets a random strategy through about 1 time in 20 -
    # seed 1 here is one of those (z = 1.7). Judged only against the controls'
    # average, about half would get through, by symmetry.
    assert sum(gates(v)["control"] for v in runs) <= 1
    assert sum(v.verdict == "PASS" for v in runs) <= 1


def test_planted_edge_passes():
    v = evaluate([make_demo("momentum", seed=1)], DonchianBreakout(), "H1",
                 MARKET, EngineConfig(), FAST)
    assert v.verdict == "PASS", v.reasons
    # a real effect is a broad hill: every nudged setting still makes money
    checked = v.probes["params"]
    assert {x["param"] for x in checked} == {"lookback", "stop_atr", "target_r"}
    assert len(checked) == 6 and all(x["mean_r"] > 0 for x in checked)
    assert not any("setting" in note for note in v.notes)


def test_nudged_values():
    from edgeproof.validate import nudged_values, tunable_params
    from edgeproof.strategies.builtin import RandomEntry
    lookback = DonchianBreakout.params[0]
    assert nudged_values(lookback, 20, 0.2) == [16, 24]
    assert nudged_values(lookback, 2, 0.2) == [3]            # at least one step, kept >= min
    target = DonchianBreakout.params[3]
    assert nudged_values(target, 0.0, 0.2) == []             # 0 means "no target"
    assert [p.name for p in tunable_params(RandomEntry())] == ["probability", "stop_atr",
                                                               "target_r"]   # no seed


def _with_spread(d, spread):
    from edgeproof.data import PriceData
    bars = d.bars.copy()
    bars["spread"] = spread
    return PriceData(d.symbol, bars, d.report)


def test_file_spread_is_a_floor_and_matches_a_constant_spread():
    from dataclasses import replace

    from edgeproof.validate import bar_spread
    d = make_demo("momentum", years=1, seed=1)
    on = replace(MARKET, use_file_spread=True)
    assert bar_spread(d, on) is None                                  # no column, no change
    low = _with_spread(d, 0.001)
    assert np.allclose(bar_spread(low, on), MARKET.spread)            # entered spread is the floor
    cfg = ValidationConfig(control_draws=5, bootstrap_reps=200, run_probes=False)
    same = evaluate([_with_spread(d, MARKET.spread)], DonchianBreakout(), "H1", on,
                    EngineConfig(), cfg)
    base = evaluate([d], DonchianBreakout(), "H1", MARKET, EngineConfig(), cfg)
    pd.testing.assert_frame_equal(same.trades, base.trades)


def test_a_rollover_spread_costs_money():
    from dataclasses import replace
    d = make_demo("momentum", years=1, seed=1)
    hour = d.bars.index.hour
    wide = _with_spread(d, np.where((hour >= 21) & (hour < 23), 0.20, MARKET.spread))
    cfg = ValidationConfig(control_draws=5, bootstrap_reps=200, run_probes=False)
    base = evaluate([wide], DonchianBreakout(), "M15", MARKET, EngineConfig(), cfg)
    real = evaluate([wide], DonchianBreakout(), "M15", replace(MARKET, use_file_spread=True),
                    EngineConfig(), cfg)
    assert real.mean_r < base.mean_r
    assert real.trades["cost_r"].max() > base.trades["cost_r"].max()


def test_several_markets_add_the_cross_market_gate():
    a = make_demo("random_walk", years=1, seed=1, symbol="AAA")
    b = make_demo("random_walk", years=1, seed=2, symbol="BBB")
    v = evaluate([a, b], DonchianBreakout(), "H1", MARKET, EngineConfig(),
                 ValidationConfig(control_draws=5, bootstrap_reps=200, run_probes=False))
    assert "symbols" in gates(v)
    assert set(v.trades["symbol"]) == {"AAA", "BBB"}
    assert list(v.per_symbol.index) == ["AAA", "BBB"]


def test_control_matches_replaying_every_draw():
    """The control resolves each trade once long and once short and samples from
    those. That must give exactly what replaying every draw from scratch gives."""
    from edgeproof import engine
    from edgeproof.validate import prepare
    d = make_demo("momentum", years=1, seed=4)
    vcfg = ValidationConfig(control_draws=6, bootstrap_reps=200, run_probes=False,
                            run_drift_free=False, seed=11)
    v = evaluate([d], DonchianBreakout(), "H1", MARKET, EngineConfig(), vcfg)
    sig, signals = prepare(d, DonchianBreakout(), "H1")
    trades = engine.run(sig, d.bars, signals, MARKET, EngineConfig())
    rng = np.random.default_rng(vcfg.seed)                 # the control draws come first
    slow = [np.nanmean(engine.replay(d.bars, trades, rng.choice([-1, 1], size=len(trades)),
                                     MARKET, EngineConfig()))
            for _ in range(vcfg.control_draws)]
    assert len(trades) > 50
    np.testing.assert_array_equal(v.control_means, np.array(slow))


def test_a_market_with_no_trades_counts_against_the_cross_market_gate():
    from edgeproof.data import PriceData
    a = make_demo("momentum", years=1, seed=1, symbol="AAA")
    b = PriceData("BBB", a.bars.iloc[:300], a.report)    # 5 hours: too short to trade
    v = evaluate([a, b], DonchianBreakout(), "H1", MARKET, EngineConfig(),
                 ValidationConfig(control_draws=5, bootstrap_reps=200, run_probes=False))
    assert list(v.per_symbol.index) == ["AAA", "BBB"]
    assert v.per_symbol.loc["BBB", "trades"] == 0
    gate = next(g for g in v.gates if g.key == "symbols")
    assert gate.value.endswith("of 2 positive")
    assert gate.passed is False                           # 1 of 2 is short of 2 of 2


def test_holdout_text_without_the_drift_free_run():
    v = evaluate([make_demo("momentum", years=1, seed=1)], DonchianBreakout(), "H1", MARKET,
                 EngineConfig(), ValidationConfig(control_draws=5, bootstrap_reps=200,
                                                  run_probes=False, run_drift_free=False))
    gate = next(g for g in v.gates if g.key == "holdout")
    assert "nan" not in gate.value


class Cheater(Strategy):
    name = "cheater"
    params = (Param("x", 1),)

    def generate(self, bars):
        nxt = bars["close"].shift(-1)                     # tomorrow's close: lookahead
        d = np.where(nxt > bars["close"], 1, np.where(nxt < bars["close"], -1, 0))
        return market_signals(bars, d, 2.0, 2.0)


def test_lookahead_is_detected():
    d = make_demo("random_walk", years=1, seed=1)
    v = evaluate([d], Cheater(), "H1", MARKET, EngineConfig(),
                 ValidationConfig(control_draws=5, bootstrap_reps=200, run_probes=False))
    assert gates(v)["lookahead"] is False
    assert v.verdict == "FAIL"


def test_cap_top_spares_a_fixed_payoff_and_breaks_outliers():
    steady = np.array([2.0] * 40 + [-1.0] * 60)                  # +0.2R, no outliers
    lucky = np.array([30.0] * 3 + [-0.5] * 97)                   # +0.415R from 3 trades
    assert cap_top(steady, 0.05) > 0
    assert cap_top(lucky, 0.05) < 0


def test_detrend_removes_each_years_drift():
    idx = pd.date_range("2022-01-01", "2024-12-31", freq="1D", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.full(len(idx), 0.001)))       # +0.1% a day
    bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    out, _ = detrend_yearly(bars)
    r = np.log(out["close"]).diff().fillna(0.0)
    for _, grp in r.groupby(r.index.year):
        assert abs(grp.mean()) < 1e-5                                 # from 1e-3
    assert abs(np.log(out["close"].iloc[-1] / out["close"].iloc[0])) < 0.01  # was +1.09


@pytest.mark.parametrize("cls_name", ["RandomEntry", "MovingAverageCross", "DonchianBreakout",
                                      "ZScore", "InsideBarBreakout", "Quasimodo"])
def test_builtin_strategies_do_not_look_ahead(cls_name):
    from edgeproof.data import add_atr, resample
    from edgeproof.strategies import builtin
    bars = add_atr(resample(make_demo("random_walk", years=1, seed=5).bars, "M15"))
    ok, msg = lookahead_check(getattr(builtin, cls_name)(), bars)
    assert ok, msg
