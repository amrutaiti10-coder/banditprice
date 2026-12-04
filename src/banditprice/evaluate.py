"""Benchmark all pricing agents, stationary and with a mid-run demand shift.

    python -m banditprice.evaluate            (or:  banditprice)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .agents import ContextualThompson, LogisticThompson
from .env import PRICES, SEGMENTS, PricingEnv
from .simulate import benchmark, final_prices


def print_table(title: str, summary: dict) -> None:
    print(f"\n{title}")
    print(f"{'agent':34s} {'cum. regret':>12s} {'% of max revenue':>17s} {'optimal price (last 1000)':>26s}")
    for name, s in summary.items():
        print(f"{name:34s} {s['final_regret']:12.0f} {s['revenue_pct']:17.1%} {s['late_optimal']:26.0%}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=6000)
    ap.add_argument("--plot", default="assets/regret.png")
    a = ap.parse_args(argv)
    seeds = range(a.seeds)

    env = PricingEnv()
    print("Hidden optimum per segment (before any demand shift):")
    for s, name in enumerate(SEGMENTS):
        print(f"  {name:16s} best price ${PRICES[env.optimal_arm(s)]:.0f}")
    c1, s1 = benchmark(False, seeds, a.horizon)
    c2, s2 = benchmark(True, seeds, a.horizon)
    print_table(f"Stationary demand ({a.seeds} seeds x {a.horizon} customers)", s1)
    print_table(f"Demand shock at round {a.horizon // 2}: price sensitivity x2.5 ({a.seeds} seeds)", s2)

    p1 = final_prices(LogisticThompson(seed=0), a.horizon)
    print("\nPrices learned by Logistic Thompson (stationary run): " + ", ".join(f"{k} ${v:.0f}" for k, v in p1.items()))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        for k, v in c1.items():
            ax[0].plot(v, label=k)
        for k, v in c2.items():
            ax[1].plot(v, label=k)
        ax[1].axvline(a.horizon // 2, ls="--", color="gray")
        ax[0].set(title="Stationary demand", xlabel="customers", ylabel="cumulative regret (lower is better)")
        ax[1].set(title="Demand shock (dashed line)", xlabel="customers")
        ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
        fig.tight_layout()
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=130)
        print(f"saved {a.plot}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
