"""Broker and symbol settings: everything that turns a price move into money.

All prices are in the instrument's own quote units (USD for XAUUSD, EURUSD,
US500; JPY for USDJPY). ``quote_to_account`` converts quote-currency P&L into
your account currency - 1.0 when they are the same.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass
class MarketSpec:
    symbol: str = "SYMBOL"
    #: Bid/ask spread in price units. Charged through the fills: longs buy the ask
    #: and sell the bid, shorts the reverse.
    spread: float = 0.0
    #: Round-turn commission per 1.0 lot, in account currency.
    commission_per_lot: float = 0.0
    #: Adverse slippage in price units on market entries, stop exits and time exits.
    #: Limit entries and take-profits fill at their price.
    slippage: float = 0.0
    #: Overnight financing per 1.0 lot per night, in account currency (negative = you pay).
    swap_long: float = 0.0
    swap_short: float = 0.0
    #: Units of the instrument in 1.0 lot (FX 100,000; gold 100 oz; index CFDs usually 1).
    contract_size: float = 1.0
    #: Account leverage, 1:N.
    leverage: float = 100.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 100.0
    #: Multiply quote-currency P&L by this to get account currency.
    quote_to_account: float = 1.0
    #: What the data's prices are: "bid" (MT4/MT5 exports) or "mid".
    price_is: str = "bid"
    #: Use the spread recorded for each bar in the price file (MT5 exports have
    #: one), with ``spread`` as the minimum. Ignored when the file has none.
    use_file_spread: bool = False

    # ------------------------------------------------------------ derived
    def per_unit(self, amount_per_lot: float) -> float:
        """An account-currency amount per 1.0 lot, expressed in price units."""
        denom = self.contract_size * self.quote_to_account
        return amount_per_lot / denom if denom else 0.0

    def offsets(self, cost_mult: float = 1.0) -> tuple[float, float]:
        """(bid offset, ask offset) to add to a data price."""
        s = self.spread * cost_mult
        return (-s / 2, s / 2) if self.price_is == "mid" else (0.0, s)

    def scaled(self, mult: float) -> MarketSpec:
        """Every trading cost multiplied by ``mult`` - for cost stress tests."""
        return replace(self, spread=self.spread * mult,
                       commission_per_lot=self.commission_per_lot * mult,
                       slippage=self.slippage * mult,
                       swap_long=self.swap_long * mult if self.swap_long < 0 else self.swap_long,
                       swap_short=self.swap_short * mult if self.swap_short < 0 else self.swap_short)

    def as_dict(self) -> dict:
        return asdict(self)


#: Typical retail values to start from. They vary by broker and account type -
#: check yours. Spreads are typical, not minimum.
PRESETS: dict[str, MarketSpec] = {
    "XAUUSD (gold)": MarketSpec("XAUUSD", spread=0.20, commission_per_lot=7.0, slippage=0.05,
                                swap_long=-45.0, swap_short=20.0, contract_size=100,
                                leverage=100, min_lot=0.01, lot_step=0.01, max_lot=50),
    "EURUSD": MarketSpec("EURUSD", spread=0.00008, commission_per_lot=7.0, slippage=0.00002,
                         swap_long=-7.0, swap_short=2.0, contract_size=100_000,
                         leverage=100, min_lot=0.01, lot_step=0.01, max_lot=100),
    "GBPUSD": MarketSpec("GBPUSD", spread=0.00012, commission_per_lot=7.0, slippage=0.00002,
                         swap_long=-5.0, swap_short=1.0, contract_size=100_000,
                         leverage=100, min_lot=0.01, lot_step=0.01, max_lot=100),
    "USDJPY": MarketSpec("USDJPY", spread=0.012, commission_per_lot=7.0, slippage=0.003,
                         swap_long=12.0, swap_short=-25.0, contract_size=100_000,
                         leverage=100, min_lot=0.01, lot_step=0.01, max_lot=100,
                         quote_to_account=1 / 150),
    "US500 (S&P 500 CFD)": MarketSpec("US500", spread=0.5, slippage=0.25, swap_long=-1.2,
                                      swap_short=0.4, contract_size=1, leverage=20,
                                      min_lot=0.1, lot_step=0.1, max_lot=500),
    "NAS100 (Nasdaq CFD)": MarketSpec("NAS100", spread=1.5, slippage=0.75, swap_long=-4.0,
                                      swap_short=1.5, contract_size=1, leverage=20,
                                      min_lot=0.1, lot_step=0.1, max_lot=500),
    "US30 (Dow CFD)": MarketSpec("US30", spread=2.5, slippage=1.0, swap_long=-8.0,
                                 swap_short=3.0, contract_size=1, leverage=20,
                                 min_lot=0.1, lot_step=0.1, max_lot=500),
    "BTCUSD": MarketSpec("BTCUSD", spread=15.0, slippage=5.0, swap_long=-20.0,
                         swap_short=-20.0, contract_size=1, leverage=2,
                         min_lot=0.01, lot_step=0.01, max_lot=10),
    "Custom": MarketSpec("CUSTOM"),
}


def guess_preset(symbol: str) -> str:
    """The preset whose instrument appears in ``symbol`` (a file-name prefix such
    as ``XAUUSD`` or ``GOLD``), or "Custom" when nothing matches."""
    s = symbol.upper()
    for key, spec in PRESETS.items():
        if spec.symbol != "CUSTOM" and spec.symbol in s:
            return key
    if "XAU" in s or "GOLD" in s:
        return "XAUUSD (gold)"
    if any(x in s for x in ("SPX", "SP500", "US500")):
        return "US500 (S&P 500 CFD)"
    if any(x in s for x in ("NDX", "NAS", "USTEC")):
        return "NAS100 (Nasdaq CFD)"
    if any(x in s for x in ("DJI", "DOW", "US30")):
        return "US30 (Dow CFD)"
    if "BTC" in s or "XBT" in s:
        return "BTCUSD"
    return "Custom"


def find_preset(name: str) -> str | None:
    """A preset by its full name or its instrument, ignoring case: "XAUUSD (gold)",
    "xauusd" and "gold" all find the gold preset. None if nothing matches."""
    want = name.strip().lower()
    for key, spec in PRESETS.items():
        if want in (key.lower(), spec.symbol.lower()):
            return key
    hits = [key for key in PRESETS if want and want in key.lower()]
    return hits[0] if len(hits) == 1 else None
