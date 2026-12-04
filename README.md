# BanditPrice 💸

[![CI](https://github.com/amrutaiti10-coder/banditprice/actions/workflows/ci.yml/badge.svg)](https://github.com/amrutaiti10-coder/banditprice/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Dynamic pricing as a reinforcement-learning problem.** A simulated store serves customers from four hidden segments
(students, professionals, bargain-hunters, loyal customers). Each agent picks a price, sees only *bought / didn't buy*,
and must learn the revenue-maximising price for every segment **while earning money**. This is the classic
exploration-vs-exploitation trade-off, implemented from scratch in NumPy.

![regret](assets/regret.png)

## Agents

| Agent | Idea |
|---|---|
| Random | Floor baseline |
| ε-greedy / UCB1 | Classic bandits, but **blind to the customer segment** |
| Thompson sampling | Beta posterior per price; sample, then charge `price × sampled purchase probability` |
| **Contextual Thompson** | The same, with a separate posterior per segment |
| **Logistic Thompson** | Bayesian logistic regression `P(buy) = σ(w·φ(segment, price))` with a **Laplace-approximation posterior** (Newton-Raphson MAP + Hessian covariance). It learns from *every* price it tries, because purchase probability is smooth in price |
| Discounted Thompson / Windowed Logistic | Variants that forget old data to cope with demand drift |

## Results (10 seeds × 6,000 customers; regret = revenue lost vs. an oracle that knows every segment's best price)

**Stationary demand**

| Agent | Cumulative regret ↓ | % of max revenue |
|---|---|---|
| Random | 20,972 | 75.6% |
| UCB1 (no context) | 19,304 | 77.5% |
| ε-greedy (no context) | 15,850 | 81.6% |
| Thompson (no context) | 16,071 | 81.3% |
| Contextual Thompson | 3,571 | 95.8% |
| **Logistic Thompson** | **1,400** | **98.4%** |

**Demand shock** at customer 3,000 (price sensitivity ×2.5, e.g. a competitor starts discounting)

| Agent | Cumulative regret ↓ | % of max revenue |
|---|---|---|
| ε-greedy (no context) | 12,970 | 85.0% |
| Discounted Thompson (γ=0.998) | 6,938 | 92.0% |
| Contextual Thompson | 5,603 | 93.5% |
| Logistic Thompson | 5,496 | 93.6% |
| **Logistic Thompson (window = 1,200)** | **3,070** | **96.4%** |

**Takeaways**
- **Context is worth the most.** Knowing the segment cut regret by ~75% versus the best context-blind agent.
- **Modelling structure beats counting.** The logistic agent shares information across prices and segments and halves the regret of the tabular agent.
- **Forgetting only helps if done carefully.** A sliding window cut the logistic agent's regret by 44% after the shock, but naive geometric discounting of per-arm counts made the tabular agent *worse*: each price has too little evidence to survive being discounted. I kept that negative result in the benchmark on purpose.
- The "optimal price" hit-rate is only ~60% because revenue is nearly flat around the optimum: charging $27 instead of $30 to professionals costs about 1% of that customer's revenue.

> Caveats: the simulator is synthetic, and its true demand curve is logistic, which is favourable to the logistic agent. Real
> deployments need guardrails (price-change limits, fairness constraints) and A/B validation before acting on any of this.

## Quick start
```bash
git clone https://github.com/amrutaiti10-coder/banditprice && cd banditprice
pip install -e ".[dev,ui]"
python -m pytest -q                    # 8 tests
python -m banditprice.evaluate         # reproduces the tables and assets/regret.png
python -m streamlit run app.py         # interactive: toggle the demand shock, inspect learned prices
```

## Project structure
```
src/banditprice/  env.py · agents.py · simulate.py · evaluate.py
app.py            Streamlit demo
tests/            pytest suite (reproducibility, Laplace fit, regret ordering, drift handling)
```

## Next steps
Inventory constraints, profit instead of revenue, a neural contextual bandit, offline evaluation on logged data.

## License
MIT
