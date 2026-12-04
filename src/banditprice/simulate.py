from __future__ import annotations

import numpy as np

from .agents import make_drifting, make_stationary
from .env import PricingEnv, SEGMENTS


def run_episode(agent, horizon: int = 6000, shift_at: int | None = None, seed: int = 0) -> dict:
    env = PricingEnv(horizon, shift_at, seed=seed)
    regret = np.zeros(horizon)
    revenue = np.zeros(horizon)
    best_rev = np.zeros(horizon)
    optimal_hit = np.zeros(horizon)
    arms = np.zeros((horizon, 2), dtype=int)
    for t in range(horizon):
        seg = env.next_customer()
        arm = agent.select(seg)
        exp = env.expected_revenue(seg)
        opt = env.optimal_arm(seg)
        bought = env.step(seg, arm)
        agent.update(seg, arm, bought)
        regret[t] = exp[opt] - exp[arm]
        revenue[t] = exp[arm]
        best_rev[t] = exp[opt]
        optimal_hit[t] = arm == opt
        arms[t] = (seg, arm)
    return {"regret": np.cumsum(regret), "revenue": revenue, "best": best_rev, "hit": optimal_hit, "arms": arms}


def benchmark(shift: bool = False, seeds=range(8), horizon: int = 6000) -> tuple[dict, dict]:
    """Returns ({agent name: mean cumulative-regret curve}, {agent name: summary stats})."""
    shift_at = horizon // 2 if shift else None
    make = make_drifting if shift else make_stationary
    curves: dict[str, list] = {}
    stats: dict[str, dict] = {}
    for seed in seeds:
        for agent in make(seed):
            r = run_episode(agent, horizon, shift_at, seed)
            curves.setdefault(agent.name, []).append(r["regret"])
            s = stats.setdefault(agent.name, {"final_regret": [], "revenue_pct": [], "late_optimal": []})
            s["final_regret"].append(r["regret"][-1])
            s["revenue_pct"].append(r["revenue"].sum() / r["best"].sum())
            s["late_optimal"].append(r["hit"][-1000:].mean())
    mean_curves = {k: np.mean(v, axis=0) for k, v in curves.items()}
    summary = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in stats.items()}
    return mean_curves, summary


def final_prices(agent, horizon: int = 6000, shift_at: int | None = None, seed: int = 0) -> dict:
    """Most frequently charged price per segment over the last 1000 rounds."""
    from .env import PRICES
    r = run_episode(agent, horizon, shift_at, seed)
    tail = r["arms"][-1000:]
    out = {}
    for s, name in enumerate(SEGMENTS):
        chosen = tail[tail[:, 0] == s, 1]
        out[name] = float(PRICES[np.bincount(chosen, minlength=len(PRICES)).argmax()]) if len(chosen) else float("nan")
    return out
