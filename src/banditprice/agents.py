"""Pricing agents. Interface:  select(segment) -> arm index,  update(segment, arm, bought).

Reward is revenue = price × purchase, so every agent reasons about *expected revenue*, not just purchase rate.
"""
from __future__ import annotations

import numpy as np

from .env import PRICES, SEGMENTS, sigmoid

K, S = len(PRICES), len(SEGMENTS)


class Agent:
    name = "agent"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def select(self, segment: int) -> int:  # pragma: no cover
        raise NotImplementedError

    def update(self, segment: int, arm: int, bought: int) -> None:
        pass


class RandomPricing(Agent):
    name = "Random"

    def select(self, segment):
        return int(self.rng.integers(K))


class EpsilonGreedy(Agent):
    """Context-blind: one revenue estimate per price, explore with probability ε."""
    name = "ε-greedy (no context)"

    def __init__(self, eps: float = 0.1, seed: int = 0):
        super().__init__(seed)
        self.eps, self.n, self.rev = eps, np.zeros(K), np.zeros(K)

    def select(self, segment):
        if self.rng.random() < self.eps or self.n.min() == 0:
            return int(self.rng.integers(K)) if self.n.min() > 0 else int(np.argmin(self.n))
        return int(np.argmax(self.rev / self.n))

    def update(self, segment, arm, bought):
        self.n[arm] += 1
        self.rev[arm] += PRICES[arm] * bought


class UCB(Agent):
    """UCB1 on revenue normalised to [0,1] (context-blind)."""
    name = "UCB1 (no context)"

    def __init__(self, c: float = 1.0, seed: int = 0):
        super().__init__(seed)
        self.c, self.n, self.rev, self.t = c, np.zeros(K), np.zeros(K), 0

    def select(self, segment):
        self.t += 1
        if self.n.min() == 0:
            return int(np.argmin(self.n))
        mean = self.rev / self.n / PRICES.max()
        return int(np.argmax(mean + self.c * np.sqrt(2 * np.log(self.t) / self.n)))

    def update(self, segment, arm, bought):
        self.n[arm] += 1
        self.rev[arm] += PRICES[arm] * bought


class ThompsonBeta(Agent):
    """Beta-Bernoulli Thompson sampling per price; picks argmax price × sampled purchase probability."""
    name = "Thompson (no context)"
    contextual = False

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.s = np.ones((S if self.contextual else 1, K))
        self.f = np.ones((S if self.contextual else 1, K))

    def _row(self, segment):
        return segment if self.contextual else 0

    def select(self, segment):
        r = self._row(segment)
        return int(np.argmax(PRICES * self.rng.beta(self.s[r], self.f[r])))

    def update(self, segment, arm, bought):
        r = self._row(segment)
        self.s[r, arm] += bought
        self.f[r, arm] += 1 - bought


class ContextualThompson(ThompsonBeta):
    name = "Contextual Thompson"
    contextual = True


class DiscountedThompson(ContextualThompson):
    """Forgets old evidence geometrically so it can track demand drift."""
    name = "Discounted Thompson (γ=0.998)"

    def __init__(self, gamma: float = 0.998, seed: int = 0):
        super().__init__(seed)
        self.gamma = gamma

    def update(self, segment, arm, bought):
        r = self._row(segment)
        # decay evidence toward the Beta(1,1) prior, then add the new observation
        self.s[r] = 1 + self.gamma * (self.s[r] - 1)
        self.f[r] = 1 + self.gamma * (self.f[r] - 1)
        super().update(segment, arm, bought)


def features(segment: int, arm: int) -> np.ndarray:
    z = (PRICES[arm] - 20) / 5
    onehot = np.zeros(S)
    onehot[segment] = 1
    return np.concatenate([[1.0, z], onehot[1:], onehot[1:] * z])


class LogisticThompson(Agent):
    """Bayesian logistic regression  P(buy) = σ(w·φ(segment, price))  with a Laplace-approximation posterior.
    Every `refit_every` rounds: Newton-Raphson finds the MAP weights, the Hessian gives the posterior covariance.
    Each round: sample w ~ N(w_MAP, Σ), then charge the price maximising price × σ(w·φ).
    Because it models how purchase probability changes smoothly with price, it learns from *every* price it tries."""
    name = "Logistic Thompson"

    def __init__(self, prior_precision: float = 1.0, refit_every: int = 25, window: int | None = None, seed: int = 0):
        super().__init__(seed)
        self.lam, self.every, self.window = prior_precision, refit_every, window
        self.X: list[np.ndarray] = []
        self.y: list[int] = []
        self.d = 2 + 2 * (S - 1)
        self.w, self.cov = np.zeros(self.d), np.eye(self.d) / prior_precision
        self.table = np.stack([[features(s, a) for a in range(K)] for s in range(S)])  # (S, K, d)

    def _fit(self):
        X = np.array(self.X[-self.window:] if self.window else self.X)
        y = np.array(self.y[-self.window:] if self.window else self.y)
        w = self.w.copy()
        for _ in range(8):
            p = sigmoid(X @ w)
            grad = X.T @ (p - y) + self.lam * w
            H = (X * (p * (1 - p))[:, None]).T @ X + self.lam * np.eye(self.d)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        self.w, self.cov = w, np.linalg.inv(H)

    def select(self, segment):
        w = self.rng.multivariate_normal(self.w, self.cov)
        return int(np.argmax(PRICES * sigmoid(self.table[segment] @ w)))

    def update(self, segment, arm, bought):
        self.X.append(self.table[segment, arm])
        self.y.append(bought)
        if len(self.y) % self.every == 0:
            self._fit()


class WindowedLogisticThompson(LogisticThompson):
    name = "Logistic Thompson (window=1200)"

    def __init__(self, seed: int = 0):
        super().__init__(window=1200, seed=seed)


def make_stationary(seed: int = 0):
    return [RandomPricing(seed), EpsilonGreedy(seed=seed), UCB(seed=seed), ThompsonBeta(seed), ContextualThompson(seed),
            LogisticThompson(seed=seed)]


def make_drifting(seed: int = 0):
    return [EpsilonGreedy(seed=seed), ContextualThompson(seed), DiscountedThompson(seed=seed), LogisticThompson(seed=seed),
            WindowedLogisticThompson(seed)]
