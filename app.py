"""Streamlit demo:  python -m streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from banditprice.agents import make_drifting, make_stationary
from banditprice.env import PRICES, SEGMENTS, PricingEnv
from banditprice.simulate import run_episode

st.set_page_config(page_title="BanditPrice", page_icon="💸", layout="wide")
st.title("💸 BanditPrice: learning the best price from customer behaviour")
st.caption("Customers from four hidden segments arrive one at a time. Each agent picks a price and only sees buy / no-buy.")

with st.sidebar:
    horizon = st.slider("Customers", 1000, 8000, 4000, 500)
    shock = st.checkbox("Demand shock halfway (competitor discounts)", False)
    seed = st.number_input("Seed", 0, 99, 0)

env = PricingEnv(shift_at=horizon // 2 if shock else None)
st.subheader("Hidden truth: revenue-maximising price per segment")
st.dataframe(pd.DataFrame({"segment": SEGMENTS, "best price before shock": [f"${PRICES[env.optimal_arm(s, 0)]:.0f}" for s in range(4)],
                           "best price after shock": [f"${PRICES[env.optimal_arm(s, horizon)]:.0f}" for s in range(4)]}),
             hide_index=True, width="stretch")


@st.cache_data(show_spinner="Simulating...")
def simulate(horizon, shock, seed):
    agents = make_drifting(seed) if shock else make_stationary(seed)
    return {a.name: run_episode(a, horizon, horizon // 2 if shock else None, seed) for a in agents}


results = simulate(horizon, shock, int(seed))
fig, ax = plt.subplots(figsize=(11, 4))
for name, r in results.items():
    ax.plot(r["regret"], label=name)
if shock:
    ax.axvline(horizon // 2, ls="--", color="gray")
ax.set(xlabel="customers", ylabel="cumulative regret (lower = better)")
ax.legend(fontsize=8)
st.pyplot(fig)

pick = st.selectbox("Inspect an agent's learned prices", list(results))
tail = results[pick]["arms"][-800:]
rows = []
for s, name in enumerate(SEGMENTS):
    chosen = tail[tail[:, 0] == s, 1]
    mode = int(np.bincount(chosen, minlength=len(PRICES)).argmax()) if len(chosen) else 0
    rows.append({"segment": name, "price charged (last 800)": f"${PRICES[mode]:.0f}", "true best now": f"${PRICES[env.optimal_arm(s, horizon)]:.0f}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
