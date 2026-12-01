import pytest

from edgeproof.market import find_preset, guess_preset


@pytest.mark.parametrize("symbol, preset", [
    ("XAUUSD", "XAUUSD (gold)"), ("GOLD", "XAUUSD (gold)"), ("EURUSD", "EURUSD"),
    ("SPX500", "US500 (S&P 500 CFD)"), ("USTEC", "NAS100 (Nasdaq CFD)"),
    ("XBTUSD", "BTCUSD"), ("EURGBP", "Custom"),
])
def test_guess_preset(symbol, preset):
    assert guess_preset(symbol) == preset


@pytest.mark.parametrize("name, preset", [
    ("XAUUSD (gold)", "XAUUSD (gold)"), ("xauusd", "XAUUSD (gold)"), ("gold", "XAUUSD (gold)"),
    ("us500", "US500 (S&P 500 CFD)"), ("custom", "Custom"), ("nothing", None),
])
def test_find_preset(name, preset):
    assert find_preset(name) == preset
