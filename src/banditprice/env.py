"""Simulated storefront: customers from four segments arrive one at a time, see a price and buy (or not).

P(buy | segment, price) = sigmoid(alpha_seg - beta_seg * (price - 20) / 5). The agent never sees alpha/beta; it only
observes the segment and the purchase outcome. Optionally, demand shifts mid-way (a competitor starts discounting).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PRICES = np.array([12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0])
SEGMENTS = ["students", "professionals", "bargain-hunters", "loyal customers"]
MIX = np.array([0.30, 0.30, 0.25, 0.15])
ALPHA = np.array([0.2, 0.8, -0.3, 1.4])
BETA = np.array([0.9, 0.35, 1.2, 0.2])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class PricingEnv:
    horizon: int = 6000
    shift_at: int | None = None        # round at which price sensitivity jumps
    shift_factor: float = 2.5          # beta multiplier after the shift (competitor starts discounting)
    seed: int = 0
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.t = 0

    def beta(self, t: int | None = None) -> np.ndarray:
        t = self.t if t is None else t
        return BETA * (self.shift_factor if self.shift_at is not None and t >= self.shift_at else 1.0)

    def buy_prob(self, segment: int, t: int | None = None) -> np.ndarray:
        """True purchase probability at every price in PRICES (used for regret, hidden from agents)."""
        return sigmoid(ALPHA[segment] - self.beta(t)[segment] * (PRICES - 20) / 5)

    def expected_revenue(self, segment: int, t: int | None = None) -> np.ndarray:
        return PRICES * self.buy_prob(segment, t)

    def optimal_arm(self, segment: int, t: int | None = None) -> int:
        return int(np.argmax(self.expected_revenue(segment, t)))

    def next_customer(self) -> int:
        return int(self.rng.choice(len(SEGMENTS), p=MIX))

    def step(self, segment: int, arm: int) -> int:
        bought = int(self.rng.random() < self.buy_prob(segment)[arm])
        self.t += 1
        return bought
