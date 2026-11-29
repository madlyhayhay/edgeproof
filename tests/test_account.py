import pandas as pd
import pytest

from edgeproof.account import AccountConfig, simulate
from edgeproof.market import MarketSpec


def one_trade(stop_dist, r=1.0, entry=100.0):
    t = pd.Timestamp("2024-01-02", tz="UTC")
    return pd.DataFrame({"entry_time": [t], "exit_time": [t + pd.Timedelta(hours=1)],
                         "direction": [1], "r": [r], "stop_dist": [stop_dist],
                         "entry": [entry], "mae_r": [-0.5]})


MARKET = MarketSpec(contract_size=100, leverage=30, min_lot=0.01, lot_step=0.01, max_lot=1000)


def test_leverage_caps_the_position():
    # 1% of 10,000 over a 0.01 stop wants 100 lots; 1:30 margin allows 30
    res = simulate(one_trade(0.01), MARKET, AccountConfig(balance=10_000, risk_pct=1.0))
    row = res.ledger.iloc[0]
    assert row["lots"] == pytest.approx(30.0)
    assert row["status"] == "cut to fit leverage"
    assert row["pnl"] == pytest.approx(1.0 * 0.01 * 30 * 100)


@pytest.mark.parametrize("policy, lots, status", [
    ("skip", 0.0, "skipped: below min lot"),
    ("round_up", 0.01, "rounded up to min lot"),
])
def test_below_minimum_lot(policy, lots, status):
    # 1% = 100 at risk; a 200-point stop on a 100-unit contract wants 0.005 lots
    res = simulate(one_trade(200.0), MARKET,
                   AccountConfig(balance=10_000, risk_pct=1.0, min_lot_policy=policy))
    row = res.ledger.iloc[0]
    assert row["lots"] == pytest.approx(lots)
    assert row["status"] == status


def test_fixed_lots_and_pnl():
    res = simulate(one_trade(2.0, r=-1.0), MARKET,
                   AccountConfig(balance=10_000, sizing="fixed_lots", lots=0.5))
    assert res.stats["net_pnl"] == pytest.approx(-1.0 * 2.0 * 0.5 * 100)


def test_required_leverage_is_reported():
    res = simulate(one_trade(0.01), MARKET, AccountConfig(balance=10_000, risk_pct=1.0))
    # 100 lots x 100 units x 100 price = 1,000,000 notional on 10,000 equity
    assert res.stats["max_leverage_needed"] == pytest.approx(100.0)
