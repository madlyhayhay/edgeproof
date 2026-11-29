"""edgeproof - a backtester built to tell you when your strategy has no edge."""

from .account import AccountConfig, AccountResult, simulate
from .data import PriceData, load_prices, resample
from .engine import EngineConfig
from .market import PRESETS, MarketSpec
from .strategy import Param, Strategy, market_signals
from .validate import Validation, ValidationConfig, evaluate, run_backtest

__version__ = "0.1.0"

__all__ = [
    "AccountConfig", "AccountResult", "EngineConfig", "MarketSpec", "PRESETS", "Param",
    "PriceData", "Strategy", "Validation", "ValidationConfig", "evaluate", "load_prices",
    "market_signals", "resample", "run_backtest", "simulate",
]
