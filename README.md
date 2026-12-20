# Portfolio Optimization Engine

![tests](https://github.com/ming3465/Portofolio-Optimization-Engine/actions/workflows/tests.yml/badge.svg)

## Overview

A Python **Portfolio Optimization Engine** that compares Markowitz mean-variance and CVaR tail-risk optimization, validated with walk-forward backtesting and Monte Carlo stress testing. Results can be explored in an interactive Streamlit dashboard.

---

## Features

1. **Historical Data Fetching**
   - Download daily prices for any tickers using `yfinance`, up to the latest close.
   - Data is cached locally so repeated runs are fast.

2. **Markowitz Mean-Variance Optimization**
   - Balances expected return against portfolio volatility.
   - Long-only, fully invested, with a maximum weight per asset.

3. **CVaR (Tail-Risk) Optimization**
   - Minimizes the average loss in the worst 5% of scenarios.
   - Solved as a convex problem with `CVXPY`.

4. **Monte Carlo Simulation**
   - Simulates thousands of future scenarios from historical data.
   - Feeds the CVaR optimizer and stress-tests portfolios (VaR, CVaR, chance of loss).

5. **Walk-Forward Backtest**
   - Rebalances monthly using only past data, with trading costs.
   - Key metrics:
     - Sharpe Ratio
     - Max Drawdown
     - Turnover
   - Compared against an equal-weight baseline.

6. **Streamlit Dashboard**
   - Today's optimal weights, backtest charts and Monte Carlo results.
   - All settings adjustable from the sidebar.

---

## Results (2011–2026, 10 ETFs)

| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Equal Weight | 7.7% | 11.0% | 0.73 | -25.8% |
| Markowitz | 6.9% | 12.3% | 0.60 | -26.1% |
| **CVaR** | 6.2% | **7.8%** | **0.81** | **-23.7%** |

![Equity curve](docs/images/equity_curve.png)

Full results: [docs/results.md](docs/results.md)

---

## File Structure

```plaintext
Portofolio-Optimization-Engine/
│
├── app.py                     # Streamlit dashboard
├── README.md                  # Project documentation
├── requirements.txt           # Dependencies
├── pyproject.toml             # Project setup
│
├── portopt/                   # Source code
│   ├── data.py                # Data fetching and caching
│   ├── optimizers.py          # Markowitz and CVaR optimizers
│   ├── monte_carlo.py         # Monte Carlo simulations
│   ├── backtest.py            # Walk-forward backtest
│   └── metrics.py             # Financial metrics
│
├── scripts/
│   └── run_backtest.py        # Generates results and charts
│
├── tests/                     # Unit tests
│
└── docs/                      # Results and charts
```

---

## Setup

```bash
git clone https://github.com/ming3465/Portofolio-Optimization-Engine.git
cd Portofolio-Optimization-Engine
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py              # launch the dashboard
python scripts/run_backtest.py    # regenerate results
pytest                            # run tests
```
