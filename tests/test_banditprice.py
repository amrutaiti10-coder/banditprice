import numpy as np
import pytest

from banditprice.agents import (ContextualThompson, EpsilonGreedy, LogisticThompson, RandomPricing, ThompsonBeta,
                                UCB, WindowedLogisticThompson, features)
from banditprice.env import PRICES, SEGMENTS, PricingEnv
from banditprice.simulate import benchmark, run_episode


def test_env_has_different_optimal_price_per_segment_and_shift_lowers_prices():
    env = PricingEnv(shift_at=100)
    best = [PRICES[env.optimal_arm(s)] for s in range(len(SEGMENTS))]
    assert len(set(best)) == len(SEGMENTS)                      # personalisation actually matters
    after = [PRICES[env.optimal_arm(s, t=200)] for s in range(len(SEGMENTS))]
    assert all(a <= b for a, b in zip(after, best)) and after != best


def test_purchase_probability_falls_with_price():
    env = PricingEnv()
    for s in range(len(SEGMENTS)):
        assert np.all(np.diff(env.buy_prob(s)) < 0)


def test_environment_is_reproducible():
    a = run_episode(ContextualThompson(0), horizon=300, seed=4)["regret"]
    b = run_episode(ContextualThompson(0), horizon=300, seed=4)["regret"]
    np.testing.assert_allclose(a, b)


def test_feature_vector_shape():
    assert features(2, 3).shape == (8,)
    assert features(0, 0)[2:].sum() == 0                         # reference segment has no dummy terms


def test_every_agent_runs_and_returns_valid_arms():
    for agent in (RandomPricing(1), EpsilonGreedy(seed=1), UCB(seed=1), ThompsonBeta(1), ContextualThompson(1),
                  LogisticThompson(seed=1), WindowedLogisticThompson(1)):
        r = run_episode(agent, horizon=150, seed=1)
        assert r["arms"][:, 1].min() >= 0 and r["arms"][:, 1].max() < len(PRICES)
        assert r["regret"][-1] >= 0 and np.all(np.diff(r["regret"]) >= -1e-9)   # pseudo-regret never decreases


def test_logistic_laplace_fit_recovers_a_clear_signal():
    agent = LogisticThompson(seed=0, refit_every=1000)
    rng = np.random.default_rng(0)
    for _ in range(1000):
        seg, arm = int(rng.integers(4)), int(rng.integers(len(PRICES)))
        agent.update(seg, arm, int(rng.random() < 1 / (1 + np.exp(-(1.0 - 0.8 * (PRICES[arm] - 20) / 5)))))
    assert agent.w[1] < -0.3                                     # price coefficient is clearly negative


def test_learning_agents_beat_random_and_context_helps():
    _, s = benchmark(shift=False, seeds=range(2), horizon=2500)
    assert s["Contextual Thompson"]["final_regret"] < 0.5 * s["Random"]["final_regret"]
    assert s["Contextual Thompson"]["final_regret"] < s["Thompson (no context)"]["final_regret"]
    assert s["Logistic Thompson"]["revenue_pct"] > 0.9


def test_windowing_helps_logistic_model_after_demand_shock():
    _, s = benchmark(shift=True, seeds=range(3), horizon=6000)
    assert s["Logistic Thompson (window=1200)"]["final_regret"] < s["Logistic Thompson"]["final_regret"]
