"""Streamlit dashboard for the portfolio optimization engine.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from portopt import backtest as bt
from portopt import metrics
from portopt import monte_carlo as mc
from portopt.data import DEFAULT_START, DEFAULT_TICKERS, load_prices, to_returns

st.set_page_config(page_title="Portfolio Optimization Engine", layout="wide")

COLORS = {bt.EQUAL: "#8c8c8c", bt.MARKOWITZ: "#1f77b4", bt.CVAR: "#d62728"}
PCT_COLS = ["Annual Return", "Annual Volatility", "Max Drawdown", "Daily CVaR 95%", "Avg Turnover / Rebalance"]


# ---------------------------------------------------------------------------
# Cached computations
# ---------------------------------------------------------------------------

@st.cache_data(ttl=12 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def get_returns(tickers: tuple[str, ...], start: str, refresh_token: int) -> pd.DataFrame:
    return to_returns(load_prices(list(tickers), start=start, force_refresh=refresh_token > 0))


@st.cache_data(show_spinner=False)
def get_backtest(returns: pd.DataFrame, cfg_items: tuple) -> bt.BacktestResult:
    return bt.run_backtest(returns, bt.BacktestConfig(**dict(cfg_items)))


@st.cache_data(show_spinner=False)
def get_today_weights(returns: pd.DataFrame, cfg_items: tuple) -> pd.DataFrame:
    cfg = bt.BacktestConfig(**dict(cfg_items))
    return pd.DataFrame(bt.target_weights(returns.iloc[-cfg.lookback :], cfg))


@st.cache_data(show_spinner=False)
def get_simulation(returns: pd.DataFrame, n_sims: int, horizon: int, method: str, vol_scale: float) -> np.ndarray:
    return mc.simulate_daily_returns(returns, n_sims=n_sims, horizon=horizon, method=method, vol_scale=vol_scale, seed=7)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Settings")
tickers_text = st.sidebar.text_input("Tickers (comma separated)", ", ".join(DEFAULT_TICKERS))
tickers = tuple(sorted({t.strip().upper() for t in tickers_text.split(",") if t.strip()}))
start = st.sidebar.date_input("Data start date", pd.Timestamp(DEFAULT_START)).strftime("%Y-%m-%d")

st.sidebar.subheader("Portfolio rules")
max_weight = st.sidebar.slider("Max weight per asset", 0.10, 1.00, 0.40, 0.05)
cost_bps = st.sidebar.slider("Trading cost (bps)", 0, 50, 10)

st.sidebar.subheader("Markowitz")
risk_aversion = st.sidebar.slider("Risk aversion", 1.0, 50.0, 10.0, 1.0,
                                  help="Higher = cares more about volatility than return.")

st.sidebar.subheader("CVaR")
cvar_beta = st.sidebar.select_slider("Confidence level", [0.90, 0.95, 0.975, 0.99], 0.95,
                                     help="0.95 = focus on the worst 5% of scenarios.")
cvar_ra = st.sidebar.slider("Tail-risk aversion", 0.1, 5.0, 1.0, 0.1)
n_sims = st.sidebar.select_slider("Monte Carlo scenarios", [500, 1000, 2000, 5000], 1000)
mc_method = st.sidebar.selectbox("Scenario method", mc.METHODS,
                                 help="bootstrap = replay real historical days (keeps crashes and fat tails).")

st.sidebar.subheader("Walk-forward")
lookback = st.sidebar.select_slider("Lookback window (days)", [126, 252, 504, 756], 252)
rebalance_every = st.sidebar.select_slider("Rebalance every (days)", [5, 10, 21, 63], 21)

if "refresh" not in st.session_state:
    st.session_state.refresh = 0
if st.sidebar.button("Refresh data now"):
    st.session_state.refresh += 1
    st.cache_data.clear()

cfg = bt.BacktestConfig(
    lookback=lookback, rebalance_every=rebalance_every, max_weight=max_weight, cost_bps=float(cost_bps),
    risk_aversion=risk_aversion, cvar_beta=cvar_beta, cvar_risk_aversion=cvar_ra,
    n_sims=n_sims, mc_method=mc_method,
)
cfg_items = tuple(sorted(cfg.__dict__.items()))

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

st.title("Portfolio Optimization Engine")
st.caption("Markowitz mean-variance vs CVaR tail-risk optimization, "
           "validated with a walk-forward backtest and Monte Carlo stress tests.")

if len(tickers) < 2:
    st.error("Please enter at least two tickers.")
    st.stop()

try:
    returns = get_returns(tickers, start, st.session_state.refresh)
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

st.caption(f"Data: {len(returns):,} trading days, {returns.index[0]:%d %b %Y} to "
           f"**{returns.index[-1]:%d %b %Y}** (latest close).")

tab_today, tab_bt, tab_mc, tab_how = st.tabs(
    ["Today's portfolios", "Walk-forward backtest", "Monte Carlo stress test", "How it works"]
)

# ---------------------------------------------------------------------------
# Tab 1: today's weights
# ---------------------------------------------------------------------------

with tab_today:
    st.subheader(f"What each method would hold today (using the last {lookback} days)")
    weights = get_today_weights(returns, cfg_items)
    long = weights.reset_index(names="Asset").melt(id_vars="Asset", var_name="Strategy", value_name="Weight")
    fig = px.bar(long, x="Asset", y="Weight", color="Strategy", barmode="group",
                 color_discrete_map=COLORS)
    fig.update_layout(yaxis_tickformat=".0%", height=420, legend_title=None)
    st.plotly_chart(fig, width="stretch")

    window = returns.iloc[-lookback:]
    ann_mu = window.mean() * 252
    ann_vol = window.std() * np.sqrt(252)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.dataframe(weights.style.format("{:.1%}"), width="stretch")
    with col2:
        st.markdown("**Asset stats over the lookback window**")
        st.dataframe(pd.DataFrame({"Return (ann.)": ann_mu, "Volatility (ann.)": ann_vol})
                     .style.format("{:.1%}"), width="stretch")

# ---------------------------------------------------------------------------
# Tab 2: backtest
# ---------------------------------------------------------------------------

with tab_bt:
    with st.spinner("Running walk-forward backtest (one optimization per rebalance)..."):
        try:
            result = get_backtest(returns, cfg_items)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    table = result.metrics()
    best = table["Sharpe Ratio"].idxmax()
    cols = st.columns(len(table))
    for col, (name, row) in zip(cols, table.iterrows()):
        col.metric(name, f"Sharpe {row['Sharpe Ratio']:.2f}",
                   f"Max drawdown {row['Max Drawdown']:.1%}", delta_color="off")
    st.dataframe(
        table.style.format({c: "{:.1%}" for c in PCT_COLS} | {"Sharpe Ratio": "{:.2f}",
                           "Calmar Ratio": "{:.2f}", "Final Value of $1": "${:.2f}"}),
        width="stretch",
    )
    st.caption(f"Best risk-adjusted result (Sharpe) in this run: **{best}**. "
               f"Every decision only used data available at that time.")

    wealth = result.wealth()
    fig = go.Figure()
    for s in wealth:
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth[s], name=s, line=dict(color=COLORS[s])))
    fig.update_layout(title="Growth of $1", yaxis_title="Value ($)", height=420, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    for s in result.returns:
        dd = metrics.drawdown_series(result.returns[s])
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=s, line=dict(color=COLORS[s])))
    fig.update_layout(title="Drawdown (distance below previous peak)", yaxis_tickformat=".0%",
                      height=320, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    strat = st.radio("Weights over time for", [bt.MARKOWITZ, bt.CVAR], horizontal=True)
    w_hist = result.weights[strat]
    fig = px.area(w_hist, labels={"value": "Weight", "index": "Date", "variable": "Asset"})
    fig.update_layout(yaxis_tickformat=".0%", height=380, legend_title=None)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Monte Carlo
# ---------------------------------------------------------------------------

with tab_mc:
    st.subheader("How could today's portfolios do over the next period?")
    c1, c2, c3 = st.columns(3)
    horizon = c1.select_slider("Horizon (trading days)", [5, 21, 63, 126, 252], 21)
    vol_scale = c2.slider("Stress: volatility multiplier", 1.0, 3.0, 1.0, 0.25,
                          help="2.0 = every day swings twice as much as history.")
    sim_method = c3.selectbox("Method", mc.METHODS, key="mc_method")
    hist_from = st.radio("Simulate from", ["Full history", "Lookback window only"], horizontal=True)
    base = returns if hist_from == "Full history" else returns.iloc[-lookback:]

    sims = get_simulation(base, 5000, horizon, sim_method, vol_scale)
    weights = get_today_weights(returns, cfg_items)

    rows, finals = [], {}
    for s in weights:
        paths = mc.portfolio_paths(weights[s].to_numpy(), sims)
        finals[s] = paths[:, -1] - 1
        rows.append({"Strategy": s, **mc.risk_summary(finals[s], cvar_beta)})
    summary = pd.DataFrame(rows).set_index("Strategy")
    summary.columns = ["Expected", "Median", "Volatility", f"VaR {cvar_beta:.0%}",
                       f"CVaR {cvar_beta:.0%}", "Chance of loss", "Worst case", "Best case"]
    st.dataframe(summary.style.format("{:.2%}"), width="stretch")
    st.caption(f"VaR: the loss you only exceed in the worst {1 - cvar_beta:.1%} of scenarios. "
               "CVaR: the average loss inside that worst group.")

    fig = go.Figure()
    for s, f in finals.items():
        fig.add_trace(go.Histogram(x=f, name=s, opacity=0.5, nbinsx=120, marker_color=COLORS[s]))
    fig.update_layout(barmode="overlay", title=f"Distribution of {horizon}-day returns (5,000 scenarios)",
                      xaxis_tickformat=".0%", height=380)
    st.plotly_chart(fig, width="stretch")

    pick = st.radio("Fan chart for", list(weights.columns), index=2, horizontal=True)
    paths = mc.portfolio_paths(weights[pick].to_numpy(), sims)
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    x = np.arange(paths.shape[1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=q[4], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[0], fill="tonexty", line=dict(width=0), name="5%-95%",
                             fillcolor="rgba(214,39,40,0.15)"))
    fig.add_trace(go.Scatter(x=x, y=q[3], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[1], fill="tonexty", line=dict(width=0), name="25%-75%",
                             fillcolor="rgba(214,39,40,0.3)"))
    fig.add_trace(go.Scatter(x=x, y=q[2], name="Median", line=dict(color=COLORS.get(pick, "black"))))
    fig.update_layout(title=f"{pick}: range of outcomes for $1", xaxis_title="Trading days ahead",
                      yaxis_title="Value ($)", height=380)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 4: explanations
# ---------------------------------------------------------------------------

with tab_how:
    st.markdown(
        """
### The two methods

**Markowitz mean-variance** (1952). Look at each asset's average return and how
much the assets move together (the covariance matrix). Pick the mix with the
best trade-off between expected return and *variance*. Variance punishes big
moves up just as much as big moves down.

**CVaR (Conditional Value at Risk)**. Simulate thousands of possible next
months. Sort them from worst to best and look only at the worst 5%. CVaR is the
average loss in that bad group. The optimizer picks the mix that keeps this tail
loss small while still earning a return. It cares about crashes, not about
ordinary ups and downs.

Both are **convex optimization** problems (solved with CVXPY), so the solver
always finds the true best answer for the given inputs.

### Monte Carlo simulation

Instead of assuming returns follow a bell curve, the default *bootstrap* method
builds future scenarios by stitching together random 5-day blocks of real
history. Crashes, fat tails and correlations between assets are kept as they
really were. These scenarios feed the CVaR optimizer and the stress test tab.

### Walk-forward backtest

Every month: look back one year, choose weights, hold for a month, record the
result, move forward. The model never sees the future, so the backtest is an
honest test. Trading costs are charged on every trade, and turnover shows how
much each method trades.

### Reading the metrics

* **Sharpe ratio**: return per unit of volatility. Higher is better.
* **Max drawdown**: the worst fall from a peak. Smaller is better.
* **Turnover**: share of the portfolio traded per rebalance. Lower = cheaper.
* **Equal weight** is the baseline: 1/N in everything, surprisingly hard to beat.
"""
    )
