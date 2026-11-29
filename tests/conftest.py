import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_bars(rows, start="2024-01-02 00:00", freq="1min", unit="ns"):
    """Bars from (open, high, low, close) tuples, UTC, one per ``freq``."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC").as_unit(unit)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


@pytest.fixture
def bars_factory():
    return make_bars
