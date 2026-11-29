"""How often does the gate battery pass something it shouldn't - and catch what it should?

Runs strategies on synthetic markets where the right answer is known, across
many random seeds, and reports how often each verdict comes back PASS.

    random_walk + any strategy     no edge exists           -> should almost never pass
    trending    + long-only rules  profit is pure drift     -> should almost never pass
    momentum    + random entries   profitable, but only via
                                   the bracket, not the entry -> should almost never pass
    momentum    + trend-following  a real, planted edge     -> should usually pass
                                   (persistent hidden trends, deliberately strong)

Usage:   python examples/calibrate_gates.py [seeds]        (default 20 seeds)

This takes several minutes. The numbers quoted in the README come from it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgeproof import EngineConfig, MarketSpec, ValidationConfig, evaluate  # noqa: E402
from edgeproof.strategies.builtin import (DonchianBreakout, InsideBarBreakout,  # noqa: E402
                                          MovingAverageCross, RandomEntry, ZScore)
from edgeproof.synthetic import make_demo  # noqa: E402

MARKET = MarketSpec("DEMO", spread=0.01, slippage=0.002, contract_size=100, leverage=30)

CASES = [
    # (market, strategy, timeframe, should it pass?)
    ("random_walk", RandomEntry(probability=0.05), "H1", False),
    ("random_walk", DonchianBreakout(lookback=20), "M15", False),
    ("random_walk", MovingAverageCross(fast=5, slow=20), "M15", False),
    ("random_walk", ZScore(threshold=2.0, mode="fade"), "M15", False),
    ("trending", DonchianBreakout(lookback=20, long_only=True), "H1", False),
    ("trending", MovingAverageCross(fast=20, slow=50, long_only=True), "H1", False),
    # Profitable - trends persist, so a 2R target pays off in either direction -
    # but the entry carries no information, so it should not pass.
    ("momentum", RandomEntry(probability=0.05), "H1", False),
    ("momentum", DonchianBreakout(lookback=20), "M15", True),
    ("momentum", DonchianBreakout(lookback=20), "H1", True),
    ("momentum", InsideBarBreakout(), "M15", True),
]


def main() -> None:
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    vcfg = ValidationConfig(control_draws=20, bootstrap_reps=500)
    print(f"{seeds} seeds per case; verdict PASS rate (FRAGILE counted separately)\n")
    print(f"  {'market':<12} {'strategy':<38} {'tf':<4} {'should':<7} "
          f"{'PASS':>6} {'FRAGILE':>8} {'mean R':>8}")
    t0 = time.time()
    summary = {True: [0, 0], False: [0, 0]}
    for market, strat, tf, should in CASES:
        passes = fragile = 0
        means = []
        for seed in range(1, seeds + 1):
            data = make_demo(market, seed=seed)
            v = evaluate([data], strat, tf, MARKET, EngineConfig(), vcfg)
            passes += v.verdict == "PASS"
            fragile += v.verdict == "FRAGILE"
            means.append(v.mean_r)
        summary[should][0] += passes
        summary[should][1] += seeds
        print(f"  {market:<12} {strat.name[:38]:<38} {tf:<4} {'pass' if should else 'fail':<7} "
              f"{passes / seeds:>6.0%} {fragile / seeds:>8.0%} "
              f"{sum(means) / len(means):>+8.3f}", flush=True)
    fp = summary[False][0] / max(summary[False][1], 1)
    tp = summary[True][0] / max(summary[True][1], 1)
    print(f"\n  no-edge cases passed (false positives): {fp:.1%} of {summary[False][1]} runs")
    print(f"  real-edge cases passed (power):          {tp:.1%} of {summary[True][1]} runs")
    print(f"  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
